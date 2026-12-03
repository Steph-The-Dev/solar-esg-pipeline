import logging
import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import requests
from rasterio.windows import Window, from_bounds
from shapely.geometry import box

from src.align_and_mask import _fetch_osm_buildings

logger = logging.getLogger(__name__)

MIN_SIDE_M = 400.0
MAX_SIDE_M = 2500.0
STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "solar-esg-pipeline/0.2 (https://github.com/Steph-The-Dev/solar-esg-pipeline)"


@dataclass(frozen=True)
class PresetLocation:
    label: str
    lat: float
    lon: float
    ghi_kwh_m2: int
    co2_kg_mwh: int


PRESET_LOCATIONS: dict[str, PresetLocation] = {
    "Zurich, Switzerland": PresetLocation("Zurich, Switzerland", 47.3769, 8.5417, 1130, 128),
    "Bern, Switzerland": PresetLocation("Bern, Switzerland", 46.9480, 7.4474, 1160, 128),
    "Geneva, Switzerland": PresetLocation("Geneva, Switzerland", 46.2044, 6.1432, 1250, 128),
    "Freiburg, Germany": PresetLocation("Freiburg, Germany", 47.9959, 7.8522, 1180, 380),
    "Strasbourg, France": PresetLocation("Strasbourg, France", 48.5839, 7.7455, 1160, 56),
    "Vienna, Austria": PresetLocation("Vienna, Austria", 48.2082, 16.3738, 1200, 160),
    "Copenhagen, Denmark": PresetLocation("Copenhagen, Denmark", 55.6761, 12.5683, 1025, 135),
    "Barcelona, Spain": PresetLocation("Barcelona, Spain", 41.3888, 2.1590, 1650, 175),
}


@dataclass
class LiveSceneResult:
    location_name: str
    bbox_wgs84: list[float]
    acquisition_date: str
    cloud_cover: float
    crs_str: str
    pixel_area_m2: float
    img_chw: np.ndarray
    gt_mask: np.ndarray | None
    osm_building_count: int
    osm_warning: str | None = None


def estimate_ghi_from_latitude(lat: float) -> int:
    """
    Approximates annual Global Horizontal Irradiance (kWh/m²/yr) from latitude
    for sensible default ESG initialization on custom locations.
    """
    abs_lat = min(70.0, abs(lat))
    # Smooth empirical curve: ~2050 near equator, ~1600 at 40°, ~1150 at 47.5°, ~900 at 60°
    ghi = 2100.0 - 18.5 * abs_lat - 0.03 * (abs_lat**2)
    return int(round(max(750.0, min(2200.0, ghi)) / 25.0) * 25)


def bbox_from_center(
    center_lat: float,
    center_lon: float,
    side_length_m: float = 1200.0,
) -> list[float]:
    """
    Builds a metric square WGS84 bounding box [lat_min, lon_min, lat_max, lon_max]
    clamped between MIN_SIDE_M and MAX_SIDE_M to prevent oversized cloud requests.
    """
    if not (-80.0 <= center_lat <= 80.0):
        raise ValueError("Latitude must be between -80° and 80° for UTM Sentinel-2 coverage.")
    if not (-180.0 <= center_lon <= 180.0):
        raise ValueError("Longitude must be between -180° and 180°.")

    clamped_side = max(MIN_SIDE_M, min(MAX_SIDE_M, float(side_length_m)))
    half_m = clamped_side / 2.0

    deg_lat = half_m / 111_132.0
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))
    deg_lon = half_m / (111_320.0 * cos_lat)

    return [
        round(center_lat - deg_lat, 6),
        round(center_lon - deg_lon, 6),
        round(center_lat + deg_lat, 6),
        round(center_lon + deg_lon, 6),
    ]


def geocode_place(query: str, timeout: int = 15) -> tuple[float, float, str]:
    """Resolves a place name or address to (lat, lon, display_name) via OSM Nominatim."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Please enter a non-empty city or address.")

    response = requests.get(
        NOMINATIM_URL,
        params={"q": cleaned, "format": "jsonv2", "limit": 1},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        raise ValueError(f"Could not geocode location: '{cleaned}'. Try a clearer city/country.")

    top = results[0]
    return float(top["lat"]), float(top["lon"]), str(top.get("display_name", cleaned))


def _search_best_sentinel_item(
    stac_bbox: list[float],
    max_cloud_cover: int = 20,
    timeout: int = 30,
) -> dict:
    """Queries Earth Search STAC with automatic fallback if strict summer criteria return empty."""
    attempts = [
        ("2024-05-01T00:00:00Z/2024-09-30T23:59:59Z", max_cloud_cover),
        ("2023-05-01T00:00:00Z/2024-10-31T23:59:59Z", max_cloud_cover),
        ("2023-01-01T00:00:00Z/2025-12-31T23:59:59Z", max(35, max_cloud_cover)),
    ]

    for time_range, cloud_limit in attempts:
        payload = {
            "collections": ["sentinel-2-l2a"],
            "bbox": stac_bbox,
            "datetime": time_range,
            "query": {"eo:cloud_cover": {"lt": cloud_limit}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
            "limit": 1,
        }
        resp = requests.post(STAC_SEARCH_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        features = resp.json().get("features", [])
        if features:
            return features[0]

    raise RuntimeError(
        "No low-cloud Sentinel-2 L2A imagery found for these coordinates. "
        "Please try a nearby land location."
    )


def fetch_live_scene(
    location_name: str,
    bbox_wgs84: list[float],
    max_cloud_cover: int = 20,
    include_osm_ground_truth: bool = True,
    all_touched: bool = False,
    timeout: int = 30,
) -> LiveSceneResult:
    """
    Streams a 4-band Sentinel-2 COG window into memory for any bounding box,
    and optionally fetches + rasterizes OSM building footprints for live evaluation.
    """
    stac_bbox = [bbox_wgs84[1], bbox_wgs84[0], bbox_wgs84[3], bbox_wgs84[2]]
    item = _search_best_sentinel_item(stac_bbox, max_cloud_cover=max_cloud_cover, timeout=timeout)

    acq_raw = str(item["properties"].get("datetime", "Unknown"))
    acq_date = acq_raw[:10]
    cloud_cover = float(item["properties"].get("eo:cloud_cover", 0.0))

    band_urls = [
        item["assets"]["blue"]["href"],
        item["assets"]["green"]["href"],
        item["assets"]["red"]["href"],
        item["assets"]["nir"]["href"],
    ]

    geom_wgs84 = box(*stac_bbox)
    gdf_wgs84 = gpd.GeoDataFrame({"geometry": [geom_wgs84]}, crs="EPSG:4326")

    with rasterio.open(band_urls[0]) as src:
        sat_crs = src.crs
        gdf_utm = gdf_wgs84.to_crs(sat_crs)
        window = (
            from_bounds(*gdf_utm.total_bounds, transform=src.transform)
            .round_offsets()
            .round_lengths()
        )
        height = max(1, int(window.height))
        width = max(1, int(window.width))
        win_transform = rasterio.windows.transform(window, src.transform)
        pixel_area_m2 = abs(float(win_transform.a) * float(win_transform.e))

    bands = []
    for url_band in band_urls:
        with rasterio.open(url_band) as band_src:
            bands.append(band_src.read(1, window=window))
    img_chw = np.stack(bands, axis=0)

    gt_mask: np.ndarray | None = None
    osm_count = 0
    osm_warning: str | None = None

    if include_osm_ground_truth:
        try:
            win_bounds = rasterio.windows.bounds(Window(0, 0, width, height), win_transform)
            win_geom = box(*win_bounds)
            win_gdf = gpd.GeoDataFrame({"geometry": [win_geom]}, crs=sat_crs)
            osm_bbox = tuple(float(x) for x in win_gdf.to_crs("EPSG:4326").total_bounds)

            buildings = _fetch_osm_buildings(osm_bbox)
            if not buildings.empty:
                buildings = buildings[
                    buildings.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
                ]
            osm_count = len(buildings)

            if osm_count > 0:
                buildings_utm = buildings.to_crs(sat_crs)
                shapes = ((poly, 1) for poly in buildings_utm.geometry)
                gt_mask = rasterio.features.rasterize(
                    shapes=shapes,
                    out_shape=(height, width),
                    transform=win_transform,
                    fill=0,
                    all_touched=all_touched,
                    dtype=np.uint8,
                )
            else:
                gt_mask = np.zeros((height, width), dtype=np.uint8)
                osm_warning = "No mapped buildings found in OpenStreetMap for this window."
        except Exception as exc:  # noqa: BLE001
            logger.warning("OSM ground-truth fetch failed: %s", exc)
            osm_warning = f"OSM ground-truth unavailable ({exc}); showing AI detection only."

    return LiveSceneResult(
        location_name=location_name,
        bbox_wgs84=bbox_wgs84,
        acquisition_date=acq_date,
        cloud_cover=cloud_cover,
        crs_str=str(sat_crs),
        pixel_area_m2=pixel_area_m2,
        img_chw=img_chw,
        gt_mask=gt_mask,
        osm_building_count=osm_count,
        osm_warning=osm_warning,
    )
