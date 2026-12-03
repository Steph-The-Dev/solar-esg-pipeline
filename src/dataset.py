import logging
from pathlib import Path
from typing import Literal

import albumentations as alb
import numpy as np
import rasterio
import torch
from albumentations.pytorch import ToTensorV2
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset

from src.config_schema import FullConfig, get_resolved_config

logger = logging.getLogger(__name__)

SplitMode = Literal["train", "val", "all"]


def compute_spatial_split_col(width: int, val_split: float) -> int:
    """
    Computes the column index separating the West training region [0, split_col)
    from the East held-out validation region [split_col, width).
    """
    if width < 2 or val_split <= 0.0:
        return width
    split_col = int(round(width * (1.0 - val_split)))
    return max(1, min(width - 1, split_col))


class SolarRoofDataset(Dataset):
    """
    Lazy-loading PyTorch Dataset for multi-spectral Sentinel-2 GeoTIFF imagery.
    Supports strict spatial train/validation splitting to prevent geographic data leakage.
    """

    def __init__(
        self,
        image_path: str,
        mask_path: str,
        patch_size: int = 64,
        length: int = 100,
        transform: alb.Compose | None = None,
        normalization_factor: float = 4000.0,
        split: SplitMode = "all",
        val_split: float = 0.25,
    ) -> None:
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}.")
        if normalization_factor <= 0:
            raise ValueError(
                f"normalization_factor must be positive, got {normalization_factor}."
            )

        self.image_path = image_path
        self.mask_path = mask_path
        self.patch_size = patch_size
        self.length = length
        self.transform = transform
        self.normalization_factor = normalization_factor
        self.split = split
        self.val_split = val_split

        with rasterio.open(self.image_path) as src:
            self.width = src.width
            self.height = src.height

        with rasterio.open(self.mask_path) as mask_src:
            if (mask_src.width, mask_src.height) != (self.width, self.height):
                raise ValueError(
                    f"Image dimensions ({self.width}x{self.height}) do not match "
                    f"mask dimensions ({mask_src.width}x{mask_src.height})."
                )

        if split == "all" and (patch_size > self.width or patch_size > self.height):
            raise ValueError(
                f"patch_size ({patch_size}) exceeds raster dimensions "
                f"({self.width}x{self.height})."
            )

        split_col = compute_spatial_split_col(self.width, val_split)
        if split == "train" and val_split > 0.0:
            self.col_start, self.col_end = 0, split_col
        elif split == "val" and val_split > 0.0:
            self.col_start, self.col_end = split_col, self.width
        else:
            self.col_start, self.col_end = 0, self.width

        logger.info(
            "Dataset initialized (split=%s, cols=%d..%d, raster=%dx%d).",
            self.split,
            self.col_start,
            self.col_end,
            self.width,
            self.height,
        )

    def __len__(self) -> int:
        return self.length

    def __getitem__(
        self, idx: int
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        """Samples a random window strictly inside the assigned spatial split."""
        region_w = self.col_end - self.col_start
        eff_h = min(self.patch_size, self.height)
        eff_w = min(self.patch_size, region_w)

        top = int(np.random.randint(0, self.height - eff_h + 1))
        left = int(np.random.randint(self.col_start, self.col_end - eff_w + 1))
        window = Window(left, top, eff_w, eff_h)

        with rasterio.open(self.image_path) as src:
            img_data = src.read(window=window)

        with rasterio.open(self.mask_path) as src:
            mask_patch = src.read(1, window=window)

        # Pad strictly inside the split if the split strip is narrower than patch_size
        pad_h = self.patch_size - eff_h
        pad_w = self.patch_size - eff_w
        if pad_h > 0 or pad_w > 0:
            pad_mode = "reflect" if eff_h > 1 and eff_w > 1 else "edge"
            img_data = np.pad(img_data, ((0, 0), (0, pad_h), (0, pad_w)), mode=pad_mode)
            mask_patch = np.pad(mask_patch, ((0, pad_h), (0, pad_w)), mode=pad_mode)

        img_data = np.clip(img_data.astype(np.float32) / self.normalization_factor, 0.0, 1.0)
        img_patch = np.transpose(img_data, (1, 2, 0))

        if self.transform is not None:
            augmented = self.transform(image=img_patch, mask=mask_patch)
            img_patch = augmented["image"]
            mask_patch = augmented["mask"]

        if torch.is_tensor(mask_patch):
            return img_patch, mask_patch.long()
        return img_patch, mask_patch.astype(np.int64)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    SRC_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SRC_DIR.parent
    config_path = ROOT_DIR / "config.yaml"

    config: FullConfig = get_resolved_config(config_path, ROOT_DIR)

    training_transform = alb.Compose(
        [
            alb.HorizontalFlip(p=0.5),
            alb.VerticalFlip(p=0.5),
            alb.RandomRotate90(p=0.5),
            ToTensorV2(),
        ]
    )

    dataset = SolarRoofDataset(
        config.paths.sentinel_image,
        config.paths.mask_image,
        patch_size=config.training.patch_size,
        length=5,
        transform=training_transform,
        normalization_factor=config.data.normalization_factor,
        split="train",
        val_split=config.training.val_split,
    )

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    images, labels = next(iter(dataloader))
    logger.info("Image batch shape: %s | Mask batch shape: %s", images.shape, labels.shape)
    logger.info("Image range: min=%.2f, max=%.2f", images.min().item(), images.max().item())
