import numpy as np
import pytest
import torch
import torch.nn as nn

from src.inference import (
    compute_esg_metrics,
    compute_segmentation_metrics,
    create_overlay_image,
    get_pixel_area_m2,
    load_and_preprocess_image,
    pad_tensor_to_divisor,
    predict_mask,
)


class _IdentityThresholdModel(nn.Module):
    """Deterministic mock segmentation model mapping channel 0 > 0.5 to positive logits."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, :1, :, :] - 0.5) * 20.0


def test_padding_and_unpadding_zero_shift():
    """
    Regression test for the 7-pixel shift bug on non-divisible dimensions (113x114).
    Ensures pad_tensor_to_divisor + predict_mask preserves exact (row, col) coordinates.
    """
    height, width = 113, 114
    raw = torch.zeros((1, 4, height, width), dtype=torch.float32)
    # Asymmetric L-shaped building to catch any translation, flip, or crop error
    raw[:, 0, 17:29, 23:31] = 1.0
    raw[:, 0, 25:29, 31:42] = 1.0
    expected = (raw[0, 0].numpy() > 0.5).astype(np.uint8)

    padded = pad_tensor_to_divisor(raw, pad_divisor=32)
    assert padded.shape == (1, 4, 128, 128)

    pred = predict_mask(
        _IdentityThresholdModel(),
        padded,
        device=torch.device("cpu"),
        threshold=0.5,
        original_hw=(height, width),
    )

    assert pred.shape == (height, width)
    assert np.array_equal(pred, expected)


def test_load_and_pixel_area(dummy_data_paths):
    sat_path, _ = dummy_data_paths
    tensor_img, img_t, original_shape = load_and_preprocess_image(
        str(sat_path), normalization_factor=4000.0, pad_divisor=32
    )
    assert original_shape == (4, 100, 100)
    assert img_t.shape == (100, 100, 4)
    assert tensor_img.shape == (1, 4, 128, 128)
    assert get_pixel_area_m2(str(sat_path)) == pytest.approx(100.0)


def test_segmentation_metrics_and_overlay():
    gt = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    pred = np.array([[1, 0], [1, 0]], dtype=np.uint8)

    metrics = compute_segmentation_metrics(pred, gt)
    assert metrics["tp"] == 1.0
    assert metrics["fp"] == 1.0
    assert metrics["fn"] == 1.0
    assert metrics["iou"] == pytest.approx(1.0 / 3.0)
    assert metrics["dice"] == pytest.approx(0.5)

    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    overlay = create_overlay_image(rgb, pred, gt_mask=gt, alpha=1.0)
    assert tuple(overlay[0, 0]) == (16, 185, 129)  # TP = Green
    assert tuple(overlay[1, 0]) == (239, 68, 68)   # FP = Red
    assert tuple(overlay[0, 1]) == (59, 130, 246)  # FN = Blue
    assert tuple(overlay[1, 1]) == (0, 0, 0)       # TN = Unchanged


def test_esg_physics_formula():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5, :2] = 1  # 10 pixels = 1,000 m² gross roof

    esg = compute_esg_metrics(
        mask=mask,
        pixel_area_m2=100.0,
        usable_roof_ratio=0.35,        # 350 m² usable
        solar_irradiance_kwh_m2=1150.0,
        panel_efficiency=0.20,         # 0.07 MWp, 184 kWh/m²/yr specific yield
        performance_ratio=0.80,
        co2_intensity_kg_mwh=128.0,
    )

    assert esg["gross_roof_area_m2"] == pytest.approx(1000.0)
    assert esg["usable_roof_area_m2"] == pytest.approx(350.0)
    assert esg["specific_yield_kwh_m2"] == pytest.approx(184.0)
    assert esg["capacity_mwp"] == pytest.approx(0.07)
    assert esg["annual_energy_mwh"] == pytest.approx(64.4)
    assert esg["co2_saved_tons"] == pytest.approx(64.4 * 0.128)
