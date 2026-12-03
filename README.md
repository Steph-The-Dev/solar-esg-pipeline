# Solar-ESG Pipeline

Building footprint segmentation from 4-band Sentinel-2 satellite imagery (10 m/px), paired with a Streamlit dashboard that estimates rooftop photovoltaic potential and avoided CO₂ emissions.

Originally started as a single-tile Basel proof of concept, the pipeline now trains a multi-city U-Net on OpenStreetMap building outlines, evaluates generalization on held-out spatial splits and unseen cities, and streams custom locations on the fly from Cloud-Optimized GeoTIFFs.

<!-- Add a screenshot of the dashboard here, e.g. docs/dashboard.png -->

## Pipeline

```text
STAC search (Sentinel-2 L2A) → 4-band COG crop (B, G, R, NIR) → OSM building masks → multi-city U-Net training → pixel-aligned inference → ESG dashboard
```

1. **Data download** (`download_sentinel.py`, `prepare_multicity.py`): Searches the Element 84 Earth Search STAC API for low-cloud Sentinel-2 L2A scenes and streams only the requested bounding-box window (blue, green, red, near-infrared) from Cloud-Optimized GeoTIFFs. Configured training cities cover Basel, Munich, Paris, Madrid, Amsterdam, and Milan, with Zurich held out exclusively for validation.
2. **Labels** (`align_and_mask.py`): Queries building footprints from OpenStreetMap via OSMnx (with multi-mirror Overpass failover), reprojects polygons to the raster's UTM CRS, and rasterizes binary masks using pixel-center sampling (`all_touched=False`).
3. **Dataset** (`dataset.py`): Reads random 64×64 patches lazily from disk via rasterio windows and enforces a strict West/East spatial split on the primary Basel tile so training patches never overlap the validation strip.
4. **Training** (`train.py`): ResNet-34 U-Net (`segmentation-models-pytorch`, 4 input channels, ImageNet-initialized encoder), trained with a combined `BCEWithLogits + Dice` loss for calibrated probabilities and saved at peak validation Dice.
5. **Inference & physics** (`inference.py`, `location_service.py`): Top-left anchored reflect padding to multiples of 32 preserves exact `(0, 0)` pixel registration without manual affine shifts. Rooftop PV potential is computed from GeoTIFF pixel area, usable roof fraction, Global Horizontal Irradiance (GHI), module efficiency, system performance ratio, and grid CO₂ intensity.
6. **Dashboard** (`app.py`): Interactive comparison of AI predictions against OSM ground truth (TP/FP/FN overlay and probability heatmaps), live IoU/Dice metrics, and on-the-fly streaming for preset cities, searched addresses, or custom `(lat, lon)` coordinates.

All paths, multi-city regions, training hyperparameters, and ESG defaults live in `config.yaml` and are validated with Pydantic V2.

## Tech stack

- **Deep learning:** PyTorch, segmentation-models-pytorch, Albumentations
- **Geospatial:** rasterio, GeoPandas, OSMnx, Shapely, STAC / COG, Nominatim
- **Tooling:** Streamlit, Pydantic V2, pytest, ruff, GitHub Actions, conda/mamba

## Getting started

```bash
git clone https://github.com/Steph-The-Dev/solar-esg-pipeline.git
cd solar-esg-pipeline

mamba env create -f environment.local.yml
mamba activate solar-esg-env
pip install -e .
```

The conda/mamba environment is recommended for local GPU development; `requirements.txt` provides a CPU-only setup for cloud deployment and Dev Containers.

```bash
python src/download_sentinel.py   # 1. (optional) refresh primary Basel Sentinel-2 crop
python src/align_and_mask.py      # 2. (optional) refresh Basel OSM building mask
python src/prepare_multicity.py   # 3. download multi-city training & validation tiles
python src/train.py               # 4. train the multi-city U-Net
streamlit run src/app.py          # 5. launch the Streamlit dashboard
```

A trained model (`models/solar_unet_poc.pth`) and the Basel benchmark rasters are included in the repository so the dashboard runs immediately without retraining.

## Testing

```bash
pytest tests/
ruff check src tests
```

Automated checks cover Pydantic config validation, spatial-split leakage prevention, zero-shift divisible padding, ESG physics calculations, geocoding, and U-Net forward/loss passes.

## Limitations

- **10 m spatial resolution.** Many residential buildings span only 1–2 Sentinel-2 pixels, and sub-pixel roof edges mix with streets and courtyards. Predictions represent coarse built-up roof density rather than cadastral-grade roof polygons.
- **Regional training distribution.** The multi-city training set covers European and Mediterranean cities; zero-shot accuracy will drop on markedly different roof materials, informal settlements, snow, or arid desert environments.
- **Aggregate PV assumptions.** While the ESG model accounts for usable roof fraction, local GHI, panel efficiency, and performance ratio, it does not use 3D LiDAR roof tilt/azimuth or building-by-building horizon shading.
