import copy
import logging
import random
from pathlib import Path

import albumentations as alb
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as functional
from albumentations.pytorch import ToTensorV2
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.config_schema import FullConfig, get_resolved_config
from src.dataset import SolarRoofDataset, compute_spatial_split_col
from src.prepare_multicity import get_city_paths

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CombinedBCEDiceLoss(nn.Module):
    """
    Weighted sum of BCEWithLogitsLoss and DiceLoss.
    Preserves Dice overlap optimization while producing calibrated probabilities.
    """

    def __init__(self, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + (
            1.0 - self.bce_weight
        ) * self.dice(logits, targets)


def get_dataloaders(config: FullConfig) -> DataLoader:
    """
    Builds the training DataLoader combining the primary spatial training split
    with any downloaded multi-city training tiles for cross-city generalization.
    """
    train_transform = alb.Compose(
        [
            alb.HorizontalFlip(p=0.5),
            alb.VerticalFlip(p=0.5),
            alb.RandomRotate90(p=0.5),
            alb.MultiplicativeNoise(multiplier=(0.90, 1.10), elementwise=False, p=0.5),
            ToTensorV2(),
        ]
    )

    extra_train_tiles: list[tuple[str, Path, Path]] = []
    if config.multicity.enabled:
        for region in config.multicity.regions:
            if region.role != "train":
                continue
            sat_path, mask_path = get_city_paths(config.paths.multicity_dir, region.name)
            if sat_path.is_file() and mask_path.is_file():
                extra_train_tiles.append((region.name, sat_path, mask_path))

    total_tiles = 1 + len(extra_train_tiles)
    patches_per_tile = max(8, config.training.num_patches_per_epoch // total_tiles)

    datasets: list[Dataset] = [
        SolarRoofDataset(
            config.paths.sentinel_image,
            config.paths.mask_image,
            patch_size=config.training.patch_size,
            length=patches_per_tile,
            transform=train_transform,
            normalization_factor=config.data.normalization_factor,
            split="train",
            val_split=config.training.val_split,
        )
    ]

    for city_name, sat_path, mask_path in extra_train_tiles:
        logger.info(
            "Adding multi-city training tile: %s (%d patches/epoch)",
            city_name,
            patches_per_tile,
        )
        datasets.append(
            SolarRoofDataset(
                str(sat_path),
                str(mask_path),
                patch_size=config.training.patch_size,
                length=patches_per_tile,
                transform=train_transform,
                normalization_factor=config.data.normalization_factor,
                split="all",
                val_split=0.0,
            )
        )

    combined: Dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return DataLoader(combined, batch_size=config.training.batch_size, shuffle=True)


def build_model(device: torch.device, pretrained_encoder: bool = False) -> torch.nn.Module:
    """
    Builds the 4-channel ResNet-34 U-Net segmentation model.
    When pretrained_encoder=True, initializes encoder layers from ImageNet weights.
    """
    weights = "imagenet" if pretrained_encoder else None
    logger.info("Building U-Net model (encoder_weights=%s)...", weights)
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=weights,
        in_channels=4,
        classes=1,
    ).to(device)


def _evaluate_array_pair(
    model: torch.nn.Module,
    val_img: np.ndarray,
    val_mask: np.ndarray,
    config: FullConfig,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    _, val_h, val_w = val_img.shape
    norm_img = np.clip(val_img.astype(np.float32) / config.data.normalization_factor, 0.0, 1.0)
    tensor_in = torch.from_numpy(norm_img).unsqueeze(0).to(device)

    divisor = config.inference.pad_divisor
    pad_h = (divisor - val_h % divisor) % divisor
    pad_w = (divisor - val_w % divisor) % divisor
    pad_mode = "reflect" if val_h > pad_h and val_w > pad_w else "replicate"
    padded_in = functional.pad(tensor_in, (0, pad_w, 0, pad_h), mode=pad_mode)

    target_np = (val_mask > 0).astype(np.float32)
    target = torch.from_numpy(target_np).unsqueeze(0).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits_padded = model(padded_in)
        logits = logits_padded[:, :, :val_h, :val_w]
        val_loss = float(loss_fn(logits, target).item())
        probs = torch.sigmoid(logits)
        preds = (probs >= config.inference.threshold).float()

        inter = float((preds * target).sum().item())
        pred_sum = float(preds.sum().item())
        target_sum = float(target.sum().item())
        union = pred_sum + target_sum - inter

        val_iou = inter / union if union > 0 else 1.0
        val_dice = (2.0 * inter) / (pred_sum + target_sum) if (pred_sum + target_sum) > 0 else 1.0

    return val_loss, val_iou, val_dice


def evaluate_validation_region(
    model: torch.nn.Module,
    config: FullConfig,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """
    Evaluates out-of-sample generalization across:
      1. The spatially held-out East strip of the primary Basel tile, and
      2. Any whole-city validation tiles (role='val', e.g., unseen Zurich).
    """
    with rasterio.open(config.paths.sentinel_image) as src:
        img_data = src.read()
    with rasterio.open(config.paths.mask_image) as mask_src:
        mask_data = mask_src.read(1)

    _, _, width = img_data.shape
    split_col = compute_spatial_split_col(width, config.training.val_split)
    basel_val_img = img_data if split_col >= width else img_data[:, :, split_col:]
    basel_val_mask = mask_data if split_col >= width else mask_data[:, split_col:]

    results = [_evaluate_array_pair(model, basel_val_img, basel_val_mask, config, loss_fn, device)]

    if config.multicity.enabled:
        for region in config.multicity.regions:
            if region.role != "val":
                continue
            sat_path, mask_path = get_city_paths(config.paths.multicity_dir, region.name)
            if sat_path.is_file() and mask_path.is_file():
                with rasterio.open(sat_path) as c_src:
                    c_img = c_src.read()
                with rasterio.open(mask_path) as m_src:
                    c_mask = m_src.read(1)
                results.append(_evaluate_array_pair(model, c_img, c_mask, config, loss_fn, device))

    mean_loss = float(np.mean([r[0] for r in results]))
    mean_iou = float(np.mean([r[1] for r in results]))
    mean_dice = float(np.mean([r[2] for r in results]))
    return mean_loss, mean_iou, mean_dice


def train_model(config: FullConfig) -> dict[str, float]:
    """
    Executes multi-city / spatially split training and saves the best validation checkpoint.
    """
    set_seed(config.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Initializing training pipeline on device: %s", device)

    epochs = config.training.epochs
    save_path = Path(config.paths.model_weights)

    dataloader = get_dataloaders(config)
    model = build_model(device, pretrained_encoder=config.training.pretrained_encoder)

    loss_fn = CombinedBCEDiceLoss(bce_weight=config.training.bce_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.training.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_dice = -1.0
    best_metrics = {"val_loss": float("inf"), "val_iou": 0.0, "val_dice": 0.0}
    best_state = copy.deepcopy(model.state_dict())

    logger.info(
        "Starting training for %d epochs (%d batches/epoch, bce_weight=%.2f)...",
        epochs,
        len(dataloader),
        config.training.bce_weight,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device).float().unsqueeze(1)

            predictions = model(images)
            loss = loss_fn(predictions, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())

        scheduler.step()
        avg_train_loss = epoch_loss / len(dataloader)
        val_loss, val_iou, val_dice = evaluate_validation_region(model, config, loss_fn, device)

        improved = ""
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_metrics = {"val_loss": val_loss, "val_iou": val_iou, "val_dice": val_dice}
            best_state = copy.deepcopy(model.state_dict())
            improved = " [Best Val Checkpoint]"

        logger.info(
            "Epoch [%d/%d] - Train Loss: %.4f | Val Loss: %.4f | Val IoU: %.4f | Val Dice: %.4f%s",
            epoch,
            epochs,
            avg_train_loss,
            val_loss,
            val_iou,
            val_dice,
            improved,
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, save_path)
    logger.info(
        "Training completed. Best checkpoint (Val IoU=%.4f, Val Dice=%.4f) saved to: %s",
        best_metrics["val_iou"],
        best_metrics["val_dice"],
        save_path,
    )
    return best_metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    SRC_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SRC_DIR.parent
    config_path = ROOT_DIR / "config.yaml"

    config_data = get_resolved_config(config_path, ROOT_DIR)
    train_model(config_data)
