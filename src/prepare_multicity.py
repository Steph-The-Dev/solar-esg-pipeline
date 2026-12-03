import argparse
import logging
from pathlib import Path

from src.align_and_mask import create_alignment_mask
from src.config_schema import FullConfig, get_resolved_config
from src.download_sentinel import download_sentinel2_cog

logger = logging.getLogger(__name__)


def get_city_paths(multicity_dir: str | Path, city_name: str) -> tuple[Path, Path]:
    """Returns standardized (sentinel_tif_path, mask_tif_path) for a named city region."""
    base = Path(multicity_dir)
    return base / f"{city_name}_sentinel2.tif", base / f"{city_name}_mask.tif"


def prepare_multicity_data(
    config: FullConfig,
    force: bool = False,
    refresh_primary_mask: bool = True,
) -> list[tuple[str, Path, Path]]:
    """
    Downloads Sentinel-2 COGs and generates CRS-aligned OSM building masks
    for all configured multi-city regions.
    """
    if refresh_primary_mask and Path(config.paths.sentinel_image).is_file():
        logger.info("Refreshing primary Basel mask (all_touched=%s)...", config.data.all_touched)
        create_alignment_mask(
            config.paths.sentinel_image,
            config.paths.mask_image,
            all_touched=config.data.all_touched,
        )

    prepared: list[tuple[str, Path, Path]] = []
    multicity_dir = Path(config.paths.multicity_dir)
    multicity_dir.mkdir(parents=True, exist_ok=True)

    for region in config.multicity.regions:
        sat_path, mask_path = get_city_paths(multicity_dir, region.name)
        logger.info("=== Preparing city '%s' (role=%s) ===", region.name, region.role)

        try:
            if force or not sat_path.is_file():
                download_sentinel2_cog(
                    bbox_wgs84=region.bbox_wgs84,
                    output_path=str(sat_path),
                    time_range=config.data.time_range,
                    max_cloud_cover=config.data.max_cloud_cover,
                )
            else:
                logger.info("Sentinel-2 raster already exists for '%s': %s", region.name, sat_path)

            if force or not mask_path.is_file():
                create_alignment_mask(
                    sentinel_path=str(sat_path),
                    output_mask_path=str(mask_path),
                    all_touched=config.data.all_touched,
                )
            else:
                logger.info("OSM mask already exists for '%s': %s", region.name, mask_path)

            prepared.append((region.name, sat_path, mask_path))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed preparing '%s' (skipping): %s", region.name, exc)

    return prepared


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Download multi-city Sentinel-2 & OSM tiles.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing tiles and masks."
    )
    parser.add_argument(
        "--refresh-basel", action="store_true", help="Also re-download the primary Basel OSM mask."
    )
    args = parser.parse_args()

    SRC_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SRC_DIR.parent
    cfg = get_resolved_config(ROOT_DIR / "config.yaml", ROOT_DIR)
    prepare_multicity_data(cfg, force=args.force, refresh_primary_mask=args.refresh_basel)
