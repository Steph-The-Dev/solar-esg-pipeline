from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config_schema import FullConfig, get_resolved_config, load_config

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"


def test_load_and_resolve_config():
    config = load_config(CONFIG_PATH)
    assert isinstance(config, FullConfig)
    assert len(config.data.bbox_wgs84) == 4
    assert 0.0 < config.inference.threshold < 1.0
    assert config.inference.pad_divisor % 32 == 0

    resolved = get_resolved_config(CONFIG_PATH, ROOT_DIR)
    assert Path(resolved.paths.sentinel_image).is_absolute()
    assert Path(resolved.paths.mask_image).is_absolute()
    assert Path(resolved.paths.model_weights).is_absolute()


def test_invalid_bbox_raises_validation_error():
    base = load_config(CONFIG_PATH).model_dump()
    base["data"]["bbox_wgs84"] = [47.60, 7.59, 47.55, 7.60]  # lat_min > lat_max
    with pytest.raises(ValidationError):
        FullConfig(**base)


def test_invalid_inference_params_raise_validation_error():
    base = load_config(CONFIG_PATH).model_dump()
    base["inference"]["threshold"] = 1.2
    with pytest.raises(ValidationError):
        FullConfig(**base)

    base2 = load_config(CONFIG_PATH).model_dump()
    base2["inference"]["pad_divisor"] = 50  # Not divisible by 32
    with pytest.raises(ValidationError):
        FullConfig(**base2)
