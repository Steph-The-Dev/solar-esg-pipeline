import logging
from pathlib import Path

import geopandas as gpd
import rasterio
import requests
from rasterio.windows import from_bounds
from shapely.geometry import box

from src.config_schema import FullConfig, get_resolved_config

logger = logging.getLogger(__name__)


def download_sentinel2_cog(
    bbox_wgs84: list[float],
    output_path: str,
    time_range: str,
    max_cloud_cover: int,
    timeout: int = 30,
) -> Path:
    """
    Searches for and downloads Sentinel-2 cloud-free imagery via the STAC API.
    Streams and crops pixel data directly from Cloud-Optimized GeoTIFFs (COGs).

    Args:
        bbox_wgs84: Bounding box in WGS84 coordinates [lat_min, lon_min, lat_max, lon_max].
        output_path: Path to save the resulting 4-band GeoTIFF (Blue, Green, Red, NIR).
        time_range: ISO-8601 datetime interval (e.g., "2023-05-01T00:00:00Z/2023-09-30T23:59:59Z").
        max_cloud_cover: Maximum allowed cloud cover percentage (0-100).
        timeout: HTTP timeout in seconds for the STAC search request.

    Returns:
        Resolved Path to the written GeoTIFF.

    Raises:
         requests.HTTPError: When the STAC API returns an error status.
         RuntimeError: When no matching Sentinel-2 scene is found.
    """
    logger.info("Searching for cloud-free Sentinel-2 images via STAC API...")

    url = "https://earth-search.aws.element84.com/v1/search"
    # Convert [lat_min, lon_min, lat_max, lon_max] -> STAC [min_lon, min_lat, max_lon, max_lat]
    stac_bbox = [bbox_wgs84[1], bbox_wgs84[0], bbox_wgs84[3], bbox_wgs84[2]]

    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": stac_bbox,
        "datetime": time_range,
        "query": {"eo:cloud_cover": {"lt": max_cloud_cover}},
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        "limit": 1,
    }

    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()

    items = response.json().get("features", [])
    if not items:
        raise RuntimeError(
            f"No Sentinel-2 scenes with <{max_cloud_cover}% cloud cover "
            f"found in range {time_range} for bbox {bbox_wgs84}."
        )

    item = items[0]
    logger.info(
        "Scene found — acquisition: %s, cloud cover: %.2f%%",
        item["properties"]["datetime"],
        item["properties"]["eo:cloud_cover"],
    )

    geom = box(*stac_bbox)
    gdf_wgs84 = gpd.GeoDataFrame({"geometry": [geom]}, crs="EPSG:4326")

    band_urls = [
        item["assets"]["blue"]["href"],
        item["assets"]["green"]["href"],
        item["assets"]["red"]["href"],
        item["assets"]["nir"]["href"],
    ]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Streaming and cropping pixel data from COG...")

    with rasterio.open(band_urls[0]) as src:
        sat_crs = src.crs
        gdf_utm = gdf_wgs84.to_crs(sat_crs)
        utm_bounds = gdf_utm.total_bounds

        window = from_bounds(*utm_bounds, transform=src.transform).round_offsets().round_lengths()
        height = max(1, int(window.height))
        width = max(1, int(window.width))

        out_meta = src.meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "transform": rasterio.windows.transform(window, src.transform),
                "count": 4,
            }
        )

    with rasterio.open(out_file, "w", **out_meta) as dest:
        for idx, url_band in enumerate(band_urls, start=1):
            logger.info("Downloading Band %d/4...", idx)
            with rasterio.open(url_band) as band_src:
                cropped_data = band_src.read(1, window=window)
                dest.write(cropped_data, idx)

    logger.info("Sentinel-2 GeoTIFF saved to: %s", out_file)
    return out_file


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    SRC_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SRC_DIR.parent
    config_path = ROOT_DIR / "config.yaml"

    config: FullConfig = get_resolved_config(config_path, ROOT_DIR)

    download_sentinel2_cog(
        bbox_wgs84=config.data.bbox_wgs84,
        output_path=config.paths.sentinel_image,
        time_range=config.data.time_range,
        max_cloud_cover=config.data.max_cloud_cover,
    )
