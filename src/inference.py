import logging
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as functional

from src.config_schema import FullConfig, get_resolved_config

logger = logging.getLogger(__name__)


def load_model(weights_path: str, device: torch.device) -> torch.nn.Module:
    """Loads the 4-channel ResNet-34 U-Net architecture and trained weights."""
    logger.info("Loading model weights from: %s", weights_path)
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=4,
        classes=1,
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model


def get_pixel_area_m2(image_path: str) -> float:
    """
    Computes the ground area (m²) of a single raster pixel from GeoTIFF metadata.
    Handles both projected meter-based CRS (e.g., UTM) and geographic degree CRS (EPSG:4326).
    """
    with rasterio.open(image_path) as src:
        res_x = abs(float(src.transform.a))
        res_y = abs(float(src.transform.e))
        if src.crs is not None and src.crs.is_geographic:
            center_lat_rad = math.radians((src.bounds.bottom + src.bounds.top) / 2.0)
            meters_per_deg_lat = 111_132.0
            meters_per_deg_lon = 111_320.0 * max(0.01, math.cos(center_lat_rad))
            return (res_x * meters_per_deg_lon) * (res_y * meters_per_deg_lat)
        return res_x * res_y


def pad_tensor_to_divisor(
    tensor_img: torch.Tensor,
    pad_divisor: int = 32,
) -> torch.Tensor:
    """
    Pads a (B, C, H, W) tensor on the bottom and right only (top-left anchored)
    so height and width are divisible by pad_divisor without shifting origin (0, 0).
    """
    _, _, height, width = tensor_img.shape
    pad_h = (pad_divisor - height % pad_divisor) % pad_divisor
    pad_w = (pad_divisor - width % pad_divisor) % pad_divisor
    if pad_h == 0 and pad_w == 0:
        return tensor_img
    pad_mode = "reflect" if height > pad_h and width > pad_w else "replicate"
    return functional.pad(tensor_img, (0, pad_w, 0, pad_h), mode=pad_mode)


def preprocess_raster_array(
    img_data: np.ndarray,
    normalization_factor: float,
    pad_divisor: int = 32,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int, int]]:
    """
    Normalizes an in-memory (C, H, W) Sentinel-2 array and pads bottom/right edges
    to a multiple of pad_divisor so predictions remain pixel-aligned.
    """
    original_shape = (int(img_data.shape[0]), int(img_data.shape[1]), int(img_data.shape[2]))
    img_norm = np.clip(img_data.astype(np.float32) / normalization_factor, 0.0, 1.0)
    img_t = np.transpose(img_norm, (1, 2, 0))

    tensor_raw = torch.from_numpy(img_norm).unsqueeze(0)
    tensor_img = pad_tensor_to_divisor(tensor_raw, pad_divisor=pad_divisor)
    return tensor_img, img_t, original_shape


def load_and_preprocess_image(
    image_path: str,
    normalization_factor: float,
    pad_divisor: int = 32,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int, int]]:
    """
    Loads a 4-band Sentinel-2 GeoTIFF, applies radiometric normalization, and pads
    bottom/right edges to a multiple of pad_divisor so predictions remain pixel-aligned.

    Returns:
        Tuple of (padded_input_tensor, normalized_hwc_array, original_chw_shape).
    """
    logger.info("Loading Sentinel-2 raster: %s", image_path)
    with rasterio.open(image_path) as src:
        img_data = src.read()
    return preprocess_raster_array(img_data, normalization_factor, pad_divisor=pad_divisor)


def predict_probabilities(
    model: torch.nn.Module,
    tensor_img: torch.Tensor,
    device: torch.device,
    original_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Runs forward-pass inference and crops the padded probability map back to exact (H, W).
    """
    tensor_img = tensor_img.to(device)
    with torch.no_grad():
        logits = model(tensor_img)
        probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()

    if original_hw is not None:
        height, width = original_hw
        probs = probs[:height, :width]
    return probs.astype(np.float32)


def predict_mask(
    model: torch.nn.Module,
    tensor_img: torch.Tensor,
    device: torch.device,
    threshold: float = 0.5,
    original_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Predicts a pixel-aligned binary building mask in {0, 1}."""
    probs = predict_probabilities(model, tensor_img, device, original_hw=original_hw)
    return (probs >= threshold).astype(np.uint8)


def extract_rgb(img_t: np.ndarray) -> np.ndarray:
    """Extracts natural-color RGB uint8 image from normalized (H, W, 4) [B, G, R, NIR] data."""
    rgb = np.dstack((img_t[:, :, 2], img_t[:, :, 1], img_t[:, :, 0]))
    p99 = float(np.percentile(rgb, 99)) if rgb.size > 0 else 1.0
    scale = p99 if p99 > 0 else 1.0
    return (np.clip(rgb / scale, 0.0, 1.0) * 255.0).astype(np.uint8)


def create_overlay_image(
    rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Blends binary prediction (and optional ground-truth comparison) onto an RGB image.
    When gt_mask is provided:
        - Green  [16, 185, 129]: True Positive (AI & OSM agree on building)
        - Red    [239, 68, 68]:  False Positive (AI predicted building, OSM background)
        - Blue   [59, 130, 246]: False Negative (OSM building missed by AI)
    """
    blended = rgb.astype(np.float32).copy()
    pred_bool = pred_mask > 0

    if gt_mask is None:
        color = np.array([239.0, 68.0, 68.0], dtype=np.float32)
        blended[pred_bool] = (1.0 - alpha) * blended[pred_bool] + alpha * color
    else:
        gt_bool = gt_mask > 0
        tp = pred_bool & gt_bool
        fp = pred_bool & (~gt_bool)
        fn = (~pred_bool) & gt_bool

        blended[tp] = (1.0 - alpha) * blended[tp] + alpha * np.array([16.0, 185.0, 129.0])
        blended[fp] = (1.0 - alpha) * blended[fp] + alpha * np.array([239.0, 68.0, 68.0])
        blended[fn] = (1.0 - alpha) * blended[fn] + alpha * np.array([59.0, 130.0, 246.0])

    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def create_probability_heatmap(
    rgb: np.ndarray,
    probs: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Blends continuous [0, 1] U-Net roof probabilities onto RGB using the magma colormap."""
    cmap = matplotlib.colormaps["magma"]
    cmap_rgb = (cmap(np.clip(probs, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)
    blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * cmap_rgb
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Computes pixel-level segmentation metrics (IoU, Dice/F1, Precision, Recall, Accuracy)."""
    pred_b = pred_mask > 0
    gt_b = gt_mask > 0

    tp = int(np.logical_and(pred_b, gt_b).sum())
    fp = int(np.logical_and(pred_b, ~gt_b).sum())
    fn = int(np.logical_and(~pred_b, gt_b).sum())
    tn = int(np.logical_and(~pred_b, ~gt_b).sum())

    union = tp + fp + fn
    iou = tp / union if union > 0 else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def compute_esg_metrics(
    mask: np.ndarray,
    pixel_area_m2: float = 100.0,
    usable_roof_ratio: float = 0.35,
    solar_irradiance_kwh_m2: float = 1150.0,
    panel_efficiency: float = 0.20,
    performance_ratio: float = 0.80,
    co2_intensity_kg_mwh: float = 128.0,
) -> dict[str, float]:
    """
    Computes physically grounded rooftop PV generation and CO2 avoidance estimates.

    Formula:
        usable_area_m2      = detected_pixels * pixel_area_m2 * usable_roof_ratio
        specific_yield      = solar_irradiance_kwh_m2 * panel_efficiency * performance_ratio
        capacity_kwp        = usable_area_m2 * panel_efficiency  (at STC 1 kW/m²)
        annual_energy_mwh   = (usable_area_m2 * specific_yield) / 1000.0
        co2_saved_tons      = (annual_energy_mwh * co2_intensity_kg_mwh) / 1000.0
    """
    num_pixels = int(np.sum(mask > 0))
    gross_roof_area_m2 = num_pixels * pixel_area_m2
    usable_roof_area_m2 = gross_roof_area_m2 * usable_roof_ratio
    specific_yield_kwh_m2 = solar_irradiance_kwh_m2 * panel_efficiency * performance_ratio
    capacity_mwp = (usable_roof_area_m2 * panel_efficiency) / 1000.0
    annual_energy_mwh = (usable_roof_area_m2 * specific_yield_kwh_m2) / 1000.0
    co2_saved_tons = (annual_energy_mwh * co2_intensity_kg_mwh) / 1000.0

    return {
        "detected_pixels": float(num_pixels),
        "gross_roof_area_m2": float(gross_roof_area_m2),
        "usable_roof_area_m2": float(usable_roof_area_m2),
        "specific_yield_kwh_m2": float(specific_yield_kwh_m2),
        "capacity_mwp": float(capacity_mwp),
        "annual_energy_mwh": float(annual_energy_mwh),
        "co2_saved_tons": float(co2_saved_tons),
    }


def visualize_inference(
    rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
) -> None:
    """Displays a side-by-side comparison of the RGB satellite image and AI detection."""
    overlay = create_overlay_image(rgb, pred_mask, gt_mask=gt_mask, alpha=0.45)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    ax1.imshow(rgb)
    ax1.set_title("Sentinel-2 Satellite Image (RGB)")
    ax1.axis("off")

    ax2.imshow(overlay)
    title = (
        "AI vs. OSM Ground Truth (Green=TP, Red=FP, Blue=FN)"
        if gt_mask is not None
        else "AI Roof Detection (U-Net)"
    )
    ax2.set_title(title)
    ax2.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def run_inference(config: FullConfig) -> None:
    """CLI entry point for running U-Net inference and displaying results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(config.paths.model_weights, device)
    tensor_img, img_t, original_shape = load_and_preprocess_image(
        config.paths.sentinel_image,
        config.data.normalization_factor,
        pad_divisor=config.inference.pad_divisor,
    )

    _, height, width = original_shape
    pred_mask = predict_mask(
        model,
        tensor_img,
        device,
        threshold=config.inference.threshold,
        original_hw=(height, width),
    )

    gt_mask = None
    mask_path = Path(config.paths.mask_image)
    if mask_path.is_file():
        with rasterio.open(mask_path) as mask_src:
            gt_mask = mask_src.read(1)
        metrics = compute_segmentation_metrics(pred_mask, gt_mask)
        logger.info(
            "Full-scene metrics — IoU: %.4f | Dice: %.4f | Precision: %.4f | Recall: %.4f",
            metrics["iou"],
            metrics["dice"],
            metrics["precision"],
            metrics["recall"],
        )

    rgb = extract_rgb(img_t)
    visualize_inference(rgb, pred_mask, gt_mask=gt_mask)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    SRC_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SRC_DIR.parent
    config_path = ROOT_DIR / "config.yaml"

    config_data: FullConfig = get_resolved_config(config_path, ROOT_DIR)
    run_inference(config_data)
