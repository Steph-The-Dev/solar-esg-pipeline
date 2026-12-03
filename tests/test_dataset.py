import albumentations as alb
import numpy as np
import pytest
import rasterio
import torch
from albumentations.pytorch import ToTensorV2

from src.dataset import SolarRoofDataset, compute_spatial_split_col


def test_dataset_initialization(dummy_data_paths):
    sat_path, mask_path = dummy_data_paths
    dataset = SolarRoofDataset(str(sat_path), str(mask_path), patch_size=32, length=10)

    assert len(dataset) == 10
    assert dataset.width == 100
    assert dataset.height == 100


def test_dataset_getitem(dummy_data_paths):
    sat_path, mask_path = dummy_data_paths
    patch_size = 32
    dataset = SolarRoofDataset(str(sat_path), str(mask_path), patch_size=patch_size, length=5)

    img, mask = dataset[0]

    assert isinstance(img, np.ndarray)
    assert isinstance(mask, np.ndarray)
    assert img.shape == (patch_size, patch_size, 4)
    assert mask.shape == (patch_size, patch_size)
    assert 0.0 <= float(img.min()) <= float(img.max()) <= 1.0


def test_dataset_with_transform(dummy_data_paths):
    sat_path, mask_path = dummy_data_paths
    patch_size = 32
    transform = alb.Compose([ToTensorV2()])

    dataset = SolarRoofDataset(
        str(sat_path),
        str(mask_path),
        patch_size=patch_size,
        length=5,
        transform=transform,
    )

    img, mask = dataset[0]
    assert torch.is_tensor(img)
    assert torch.is_tensor(mask)
    assert img.shape == (4, patch_size, patch_size)
    assert mask.shape == (patch_size, patch_size)


def test_spatial_split_prevents_data_leakage(dummy_data_paths):
    """Verifies that validation pixels never appear in training patches and vice versa."""
    sat_path, mask_path = dummy_data_paths
    val_split = 0.25
    split_col = compute_spatial_split_col(100, val_split)
    assert split_col == 75

    # Write distinct mask values: 0 in train [0:75), 1 in val [75:100)
    with rasterio.open(mask_path, "r+") as dst:
        leak_mask = np.zeros((100, 100), dtype="uint8")
        leak_mask[:, split_col:] = 1
        dst.write(leak_mask, 1)

    train_ds = SolarRoofDataset(
        str(sat_path), str(mask_path), patch_size=64, length=30, split="train", val_split=val_split
    )
    val_ds = SolarRoofDataset(
        str(sat_path), str(mask_path), patch_size=64, length=30, split="val", val_split=val_split
    )

    for i in range(len(train_ds)):
        _, m_train = train_ds[i]
        assert m_train.max() == 0, "Validation pixel leaked into training split!"

    for i in range(len(val_ds)):
        _, m_val = val_ds[i]
        assert m_val.min() == 1, "Training pixel leaked into validation split!"


def test_exact_patch_size_and_oversized_patch(dummy_data_paths):
    sat_path, mask_path = dummy_data_paths
    exact_ds = SolarRoofDataset(str(sat_path), str(mask_path), patch_size=100, length=2)
    img, mask = exact_ds[0]
    assert img.shape == (100, 100, 4)
    assert mask.shape == (100, 100)

    with pytest.raises(ValueError):
        SolarRoofDataset(str(sat_path), str(mask_path), patch_size=128, length=2, split="all")
