import logging
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import rasterio
import rasterio.features
from shapely.geometry import box

from src.config_schema import FullConfig, get_resolved_config

logger = logging.getLogger(__name__)

OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
)


def _query_osmnx_bbox(bbox_wgs84: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    west, south, east, north = bbox_wgs84
    tags = {"building": True}
    major_version = int(ox.__version__.split(".")[0])
    if major_version >= 2:
        return ox.features_from_bbox(bbox=(west, south, east, north), tags=tags)
    return ox.features_from_bbox(north=north, south=south, east=east, west=west, tags=tags)


def _fetch_osm_buildings(bbox_wgs84: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """
    Fetches OSM building geometries compatible across OSMnx v1.x/v2.x,
    with automatic failover across public Overpass API mirrors on 429/502/504 errors.
    """
    last_exc: Exception | None = None
    original_url = getattr(ox.settings, "overpass_url", None)
    original_rate_limit = getattr(ox.settings, "overpass_rate_limit", True)
    ox.settings.requests_timeout = 45
    ox.settings.overpass_rate_limit = False

    try:
        for attempt, endpoint in enumerate(OVERPASS_ENDPOINTS, start=1):
            try:
                if hasattr(ox.settings, "overpass_url"):
                    ox.settings.overpass_url = endpoint
                elif hasattr(ox.settings, "overpass_endpoint"):
                    ox.settings.overpass_endpoint = endpoint
                return _query_osmnx_bbox(bbox_wgs84)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning(
                    "Overpass mirror %s failed (attempt %d/%d): %s",
                    endpoint,
                    attempt,
                    len(OVERPASS_ENDPOINTS),
                    exc,
                )
                if attempt < len(OVERPASS_ENDPOINTS):
                    time.sleep(1.5 * attempt)
    finally:
        if original_url is not None and hasattr(ox.settings, "overpass_url"):
            ox.settings.overpass_url = original_url
        if hasattr(ox.settings, "overpass_rate_limit"):
            ox.settings.overpass_rate_limit = original_rate_limit

    assert last_exc is not None
    raise last_exc


def create_alignment_mask(
    sentinel_path: str,
    output_mask_path: str,
    all_touched: bool = False,
) -> Path:
    """
    Creates a binary mask of buildings from OSM data, CRS-aligned with a reference satellite image.

    Args:
        sentinel_path: Path to the reference Sentinel-2 GeoTIFF.
        output_mask_path: Path to save the resulting binary mask GeoTIFF.
        all_touched: If True, rasterizes all pixels touched by building polygons;
            if False (default), uses pixel-center rule to avoid inflating roof area at 10 m/px.

    Returns:
        Resolved Path to the saved binary mask GeoTIFF.
    """
    logger.info("Reading reference metadata from: %s", sentinel_path)

    with rasterio.open(sentinel_path) as src:
        sat_crs = src.crs
        sat_transform = src.transform
        sat_width = src.width
        sat_height = src.height
        sat_bounds = src.bounds
        out_meta = src.meta.copy()

    geom = box(sat_bounds.left, sat_bounds.bottom, sat_bounds.right, sat_bounds.top)
    bbox_gdf = gpd.GeoDataFrame({"geometry": [geom]}, crs=sat_crs)
    bbox_wgs84 = tuple(float(x) for x in bbox_gdf.to_crs("EPSG:4326").total_bounds)

    logger.info("Downloading building polygons via OSMnx for the satellite window...")
    buildings = _fetch_osm_buildings(bbox_wgs84)
    if not buildings.empty:
        buildings = buildings[buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]

    logger.info("%d building polygons found.", len(buildings))

    if buildings.empty:
        logger.warning("No building polygons found; writing an empty mask.")
        mask = np.zeros((sat_height, sat_width), dtype=np.uint8)
    else:
        logger.info("Reprojecting buildings to match satellite raster (%s)...", sat_crs)
        buildings_utm = buildings.to_crs(sat_crs)

        logger.info("Rasterizing vectors (all_touched=%s)...", all_touched)
        shapes = ((poly, 1) for poly in buildings_utm.geometry)
        mask = rasterio.features.rasterize(
            shapes=shapes,
            out_shape=(sat_height, sat_width),
            transform=sat_transform,
            fill=0,
            all_touched=all_touched,
            dtype=rasterio.uint8,
        )

    out_meta.update(
        {
            "driver": "GTiff",
            "count": 1,
            "dtype": rasterio.uint8,
            "nodata": None,
        }
    )

    out_file = Path(output_mask_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_file, "w", **out_meta) as dest:
        dest.write(mask, 1)

    logger.info("Mask successfully created at: %s", out_file)
    return out_file


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    SRC_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SRC_DIR.parent
    config_path = ROOT_DIR / "config.yaml"

    config: FullConfig = get_resolved_config(config_path, ROOT_DIR)

    create_alignment_mask(
        config.paths.sentinel_image,
        config.paths.mask_image,
        all_touched=config.data.all_touched,
    )
