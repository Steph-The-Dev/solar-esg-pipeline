import tempfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


@pytest.fixture
def dummy_data_paths():
    """Creates temporary 100x100 UTM 10m GeoTIFFs (4-band image + 1-band building mask)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        sat_path = tmp_path / "dummy_sat.tif"
        mask_path = tmp_path / "dummy_mask.tif"

        res = 10.0
        transform = from_origin(393920.0, 5268917.0, res, res)

        with rasterio.open(
            sat_path,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=4,
            dtype="uint16",
            crs="EPSG:32632",
            transform=transform,
        ) as dst:
            for band_idx in range(1, 5):
                dst.write(np.full((100, 100), band_idx * 1000, dtype="uint16"), band_idx)

        with rasterio.open(
            mask_path,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=1,
            dtype="uint8",
            crs="EPSG:32632",
            transform=transform,
        ) as dst:
            mask_data = np.zeros((100, 100), dtype="uint8")
            mask_data[10:30, 10:30] = 1
            dst.write(mask_data, 1)

        yield sat_path, mask_path
