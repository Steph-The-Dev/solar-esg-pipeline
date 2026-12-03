from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


def _validate_wgs84_bbox(v: list[float]) -> list[float]:
    lat_min, lon_min, lat_max, lon_max = v
    if not (-90.0 <= lat_min < lat_max <= 90.0):
        raise ValueError(
            f"Invalid latitude bounds [{lat_min}, {lat_max}]: "
            "expected -90 <= lat_min < lat_max <= 90."
        )
    if not (-180.0 <= lon_min < lon_max <= 180.0):
        raise ValueError(
            f"Invalid longitude bounds [{lon_min}, {lon_max}]: "
            "expected -180 <= lon_min < lon_max <= 180."
        )
    return v


class PathConfig(BaseModel):
    sentinel_image: str
    mask_image: str
    model_weights: str
    multicity_dir: str = "data/multicity"


class DataConfig(BaseModel):
    bbox_wgs84: list[float] = Field(..., min_length=4, max_length=4)
    time_range: str = Field(..., min_length=1)
    max_cloud_cover: int = Field(..., ge=0, le=100)
    normalization_factor: float = Field(..., gt=0.0)
    all_touched: bool = False

    @field_validator("bbox_wgs84")
    @classmethod
    def validate_bbox(cls, v: list[float]) -> list[float]:
        return _validate_wgs84_bbox(v)


class CityRegionConfig(BaseModel):
    name: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    bbox_wgs84: list[float] = Field(..., min_length=4, max_length=4)
    role: Literal["train", "val"] = "train"

    @field_validator("bbox_wgs84")
    @classmethod
    def validate_bbox(cls, v: list[float]) -> list[float]:
        return _validate_wgs84_bbox(v)


class MultiCityConfig(BaseModel):
    enabled: bool = False
    regions: list[CityRegionConfig] = Field(default_factory=list)


class TrainingConfig(BaseModel):
    patch_size: int = Field(..., ge=32)
    batch_size: int = Field(..., ge=1)
    epochs: int = Field(..., ge=1)
    learning_rate: float = Field(..., gt=0.0)
    num_patches_per_epoch: int = Field(..., ge=1)
    val_split: float = Field(default=0.25, ge=0.0, lt=0.5)
    bce_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: int = Field(default=42, ge=0)
    pretrained_encoder: bool = True


class InferenceConfig(BaseModel):
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    pad_divisor: int = Field(default=32, ge=32)

    @field_validator("pad_divisor")
    @classmethod
    def validate_divisor(cls, v: int) -> int:
        if v % 32 != 0:
            raise ValueError("pad_divisor must be a positive multiple of 32 for ResNet U-Net.")
        return v


class ESGConfig(BaseModel):
    solar_irradiance_kwh_m2: float = Field(default=1150.0, gt=0.0)
    usable_roof_ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    panel_efficiency: float = Field(default=0.20, gt=0.0, le=1.0)
    performance_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    co2_intensity_kg_mwh: float = Field(default=128.0, ge=0.0)


class FullConfig(BaseModel):
    paths: PathConfig
    data: DataConfig
    multicity: MultiCityConfig = Field(default_factory=MultiCityConfig)
    training: TrainingConfig
    inference: InferenceConfig
    esg: ESGConfig = Field(default_factory=ESGConfig)


def _resolve_path(path_str: str, root_dir: Path) -> str:
    candidate = Path(path_str)
    if candidate.is_absolute():
        return str(candidate)
    return str(root_dir / candidate)


def load_config(config_path: str | Path = "config.yaml") -> FullConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    if not isinstance(config_dict, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")
    return FullConfig(**config_dict)


def get_resolved_config(
    config_path: str | Path = "config.yaml",
    root_dir: Path | None = None,
) -> FullConfig:
    """Loads config and resolves relative paths against root_dir."""
    config = load_config(config_path)
    if root_dir is not None:
        config.paths.sentinel_image = _resolve_path(config.paths.sentinel_image, root_dir)
        config.paths.mask_image = _resolve_path(config.paths.mask_image, root_dir)
        config.paths.model_weights = _resolve_path(config.paths.model_weights, root_dir)
        config.paths.multicity_dir = _resolve_path(config.paths.multicity_dir, root_dir)
    return config
