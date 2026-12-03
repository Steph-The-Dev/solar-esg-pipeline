# Solar-ESG-Pipeline: Cloud-Native Urban Deep Learning 🛰️

An end-to-end Machine Learning pipeline for automated building footprint extraction from 4-band (RGB + NIR) Sentinel-2 satellite imagery (10 m/px) using a **Multi-City ResNet-34 U-Net**, paired with **on-the-fly STAC/COG custom location streaming** and a physically grounded **Solar PV & ESG impact estimator**.

## 🏗️ Architecture Highlights

- **Multi-City Domain Generalization:** Trained across diverse European & Mediterranean urban morphologies (`Basel`, `Munich`, `Paris`, `Madrid`, `Amsterdam`, `Milan`) with an ImageNet-pretrained ResNet-34 encoder and radiometric augmentations, validated on both a spatial holdout strip and a **100% unseen city (`Zurich`)**.
- **Live Custom Locations (`STAC + COG + Nominatim + OSM`):** Analyze the instant bundled Basel benchmark or stream any preset city, searched address, or custom `(lat, lon)` window on the fly via HTTP range requests — with optional live OpenStreetMap ground-truth verification for zero-shot IoU/Dice scoring.
- **Calibrated Segmentation (`BCE + Dice`) & Pixel-Exact Padding:** Top-left anchored reflect padding to stride-32 multiples guarantees zero spatial shift at inference, while combined BCE + Dice loss keeps confidence probabilities smooth and responsive.
- **Physically Grounded Solar PV Model:** Reads exact pixel area (`m²/px`) from GeoTIFF CRS transforms and models usable roof ratio, Global Horizontal Irradiance (GHI), module efficiency, system performance ratio (PR), and grid CO₂ intensity.
- **Strict Validation & Tooling:** Validated runtime configuration via **Pydantic V2**, automated testing via **Pytest**, and linting via **Ruff** + **GitHub Actions**.

## 🚀 Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/Steph-The-Dev/solar-esg-pipeline.git
cd solar-esg-pipeline

mamba env create -f environment.local.yml
mamba activate solar-esg-env
pip install -e .
```

### 2. Run the Pipeline
All paths, multi-city regions, training parameters, and ESG defaults are managed via `config.yaml`:

```bash
# 1. (Optional) Refresh primary Basel Sentinel-2 & OSM mask
python src/download_sentinel.py
python src/align_and_mask.py

# 2. Download multi-city training & validation tiles (Munich, Paris, Madrid, Amsterdam, Milan, Zurich)
python src/prepare_multicity.py

# 3. Train generalized Multi-City ResNet-34 U-Net
python src/train.py

# 4. Launch the interactive Streamlit Dashboard (Preset + Custom Locations)
streamlit run src/app.py
```

## 🧪 Testing & Code Quality

```bash
pytest tests/
ruff check src tests
```

## 📂 Project Structure
```text
├── .github/workflows/        # CI/CD Pipeline (Ruff + Pytest)
├── src/
│   ├── align_and_mask.py     # OSM building vector-to-raster CRS alignment
│   ├── app.py                # Streamlit Dashboard (Basel + Live Custom Locations)
│   ├── config_schema.py      # Pydantic V2 configuration validation
│   ├── dataset.py            # Lazy-loading PyTorch Dataset with spatial splits
│   ├── download_sentinel.py  # Cloud-native Sentinel-2 COG downloader
│   ├── inference.py          # Pixel-aligned U-Net inference, overlays & ESG math
│   ├── location_service.py   # Geocoding + live in-memory STAC/COG & OSM streaming
│   ├── prepare_multicity.py  # Multi-city Sentinel-2 + OSM dataset builder
│   └── train.py              # Multi-city BCE+Dice training & checkpointing
├── tests/                    # Unit & regression tests
├── config.yaml               # Central pipeline, multi-city & ESG configuration
└── pyproject.toml            # PEP 621 package & Ruff/Pytest configuration
```
