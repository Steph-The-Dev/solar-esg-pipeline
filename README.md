<div align="center">

# 🛰️ Solar-ESG Pipeline

**Detect rooftops from space. Estimate their solar potential. Quantify the CO₂ they could save.**

Building footprint segmentation from 4-band Sentinel-2 imagery (10 m/px), paired with an interactive<br>
Streamlit dashboard for rooftop photovoltaic potential and avoided emissions.

[![CI](https://github.com/Steph-The-Dev/solar-esg-pipeline/actions/workflows/main.yml/badge.svg)](https://github.com/Steph-The-Dev/solar-esg-pipeline/actions/workflows/main.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Sentinel-2](https://img.shields.io/badge/Sentinel--2-L2A%20COG-0B3D91)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)

[Highlights](#-highlights) · [Pipeline](#-pipeline) · [Dashboard](#-dashboard) · [Getting started](#-getting-started) · [Testing](#-testing) · [Limitations](#%EF%B8%8F-limitations)

</div>

<!-- Add a screenshot of the dashboard here, e.g. ![Dashboard](docs/dashboard.png) -->

---

## ✨ Highlights

- 🌍 **Multi-city training.** A U-Net learns from OpenStreetMap building outlines in Basel, Munich, Paris, Madrid, Amsterdam and Milan. Zurich is held out for validation.
- ☁️ **Cloud-native data access.** Only the needed bounding-box window is streamed from Cloud-Optimized GeoTIFFs, so full scenes are never downloaded.
- 🎯 **Leakage-free evaluation.** A strict West/East spatial split on Basel, plus zero-shot metrics on cities the model has never seen.
- 📐 **Exact pixel registration.** Top-left anchored reflect padding keeps predictions aligned with the `(0, 0)` pixel without affine hacks.
- ☀️ **ESG physics.** Detected roofs become PV capacity, annual energy and avoided CO₂, with all parameters tunable live.
- 🚀 **Runs out of the box.** A trained model and Basel demo rasters ship with the repo.

## 🔄 Pipeline

```mermaid
flowchart LR
    A["🔎 STAC search<br/>Sentinel-2 L2A"] --> B["✂️ COG window crop<br/>B · G · R · NIR"]
    C["🗺️ OpenStreetMap<br/>building footprints"] --> D["🧩 Rasterized<br/>binary masks"]
    B --> E["🧠 Multi-city<br/>U-Net training"]
    D --> E
    E --> F["📐 Pixel-aligned<br/>inference"]
    F --> G["☀️ ESG physics"]
    G --> H["📊 Streamlit<br/>dashboard"]
```

| # | Stage | Module | What happens |
|:-:|---|---|---|
| 1 | **Data download** | `download_sentinel.py`<br>`prepare_multicity.py` | Searches the Element 84 Earth Search STAC API for low-cloud Sentinel-2 L2A scenes and streams the requested window (blue, green, red, NIR) from COGs. |
| 2 | **Labels** | `align_and_mask.py` | Fetches OSM building footprints via OSMnx (with multi-mirror Overpass failover), reprojects them to the raster's UTM CRS and rasterizes them with pixel-center sampling (`all_touched=False`). |
| 3 | **Dataset** | `dataset.py` | Reads random 64×64 patches lazily through rasterio windows and enforces a West/East split so training never touches the validation strip. |
| 4 | **Training** | `train.py` | ResNet-34 U-Net (`segmentation-models-pytorch`, 4 input channels, ImageNet encoder) trained with `BCEWithLogits + Dice` and checkpointed at peak validation Dice. |
| 5 | **Inference & physics** | `inference.py`<br>`location_service.py` | Pads to multiples of 32 and predicts per-pixel roof probabilities, then converts them into PV and CO₂ figures. |
| 6 | **Dashboard** | `app.py` | Shows TP/FP/FN overlays, probability heatmaps, live IoU/Dice, and on-the-fly streaming for any location. |

All paths, regions, hyperparameters and ESG defaults live in [`config.yaml`](config.yaml) and are validated with Pydantic V2 ([`config_schema.py`](src/config_schema.py)).

<details>
<summary><b>☀️ How the ESG numbers are computed</b></summary>

<br>

$$
\begin{aligned}
A_\text{usable} &= N_\text{roof pixels} \cdot A_\text{pixel} \cdot r_\text{usable} \\
Y_\text{specific} &= \text{GHI} \cdot \eta_\text{panel} \cdot \text{PR} \\
P_\text{capacity}\ [\text{MWp}] &= A_\text{usable} \cdot \eta_\text{panel} \,/\, 1000 \\
E_\text{annual}\ [\text{MWh}] &= A_\text{usable} \cdot Y_\text{specific} \,/\, 1000 \\
\text{CO}_2\ \text{saved}\ [\text{t}] &= E_\text{annual} \cdot I_{\text{CO}_2} \,/\, 1000
\end{aligned}
$$

| Parameter | Default | Meaning |
|---|---|---|
| $A_\text{pixel}$ | from GeoTIFF | ground area of one raster pixel (≈ 100 m²) |
| $r_\text{usable}$ | 0.35 | share of roof area suitable for panels |
| GHI | 1150 kWh/m²/yr | global horizontal irradiance |
| $\eta_\text{panel}$ | 0.20 | module efficiency |
| PR | 0.80 | system performance ratio |
| $I_{\text{CO}_2}$ | 128 kg/MWh | grid carbon intensity |

</details>

## 📊 Dashboard

The Streamlit app offers four location modes in the sidebar:

| Mode | Data source | OSM ground truth |
|---|---|---|
| 🏠 **Basel (bundled demo)** | Rasters shipped in the repo, loads instantly | Bundled mask; metrics split into training (West) vs. held-out (East) |
| 🏙️ **Preset cities** | Live Sentinel-2 stream for Zurich, Bern, Geneva, Freiburg, Strasbourg, Vienna, Copenhagen or Barcelona | Optional live OSM fetch for zero-shot IoU/Dice |
| 🔍 **Search city / address** | Nominatim geocoding + live COG stream | Optional |
| 📍 **Custom coordinates** | Any `(lat, lon)` + live COG stream | Optional |

Preset cities come with local GHI and grid CO₂ defaults. Every ESG parameter can be tuned with sliders. Live scenes and geocoding results are cached for one hour.

## 🚀 Getting started

### 1 · Install

```bash
git clone https://github.com/Steph-The-Dev/solar-esg-pipeline.git
cd solar-esg-pipeline
```

<table>
<tr>
<th>🖥️ Local GPU (conda / mamba)</th>
<th>☁️ CPU-only (pip)</th>
</tr>
<tr>
<td>

```bash
mamba env create -f environment.local.yml
mamba activate solar-esg-env
pip install -e ".[dev]"
```

</td>
<td>

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
```

</td>
</tr>
<tr>
<td>Python 3.10 + CUDA 11.8, for training</td>
<td>Used by CI, Streamlit Cloud and the Dev Container</td>
</tr>
</table>

> [!TIP]
> Prefer zero setup? The repo ships a **Dev Container / GitHub Codespaces** config that installs everything and starts the dashboard on port `8501` automatically.

### 2 · Launch the dashboard

A trained model (`models/solar_unet_poc.pth`) and the Basel benchmark rasters are included, so no data download or retraining is needed:

```bash
streamlit run src/app.py
```

### 3 · (Optional) Run the full pipeline

```bash
python src/download_sentinel.py   # refresh primary Basel Sentinel-2 crop
python src/align_and_mask.py      # refresh Basel OSM building mask
python src/prepare_multicity.py   # download multi-city training & validation tiles
python src/train.py               # train the multi-city U-Net
streamlit run src/app.py          # launch the dashboard
```

> [!NOTE]
> `prepare_multicity.py` skips tiles that already exist. Use `--force` to re-download them and `--refresh-basel` to also rebuild the Basel mask. To add or move a city, edit `multicity.regions` in `config.yaml` (`role: train` or `role: val`). OSMnx responses are cached under `cache/` (git-ignored).

<details>
<summary><b>📁 Project structure</b></summary>

```text
solar-esg-pipeline/
├── config.yaml              # paths, regions, training, inference & ESG settings
├── src/
│   ├── config_schema.py     # Pydantic V2 config models + path resolution
│   ├── download_sentinel.py # STAC search + COG window download
│   ├── align_and_mask.py    # OSM footprints → rasterized building mask
│   ├── prepare_multicity.py # downloads all configured training/validation cities
│   ├── dataset.py           # lazy patch dataset with leakage-free spatial split
│   ├── train.py             # U-Net training (BCE + Dice)
│   ├── inference.py         # padding, prediction, metrics, ESG physics
│   ├── location_service.py  # geocoding, presets, on-the-fly scene streaming
│   └── app.py               # Streamlit dashboard
├── tests/                   # pytest suite
├── data/raw, data/processed # bundled Basel demo rasters
├── data/multicity/          # generated by prepare_multicity.py (git-ignored)
└── models/solar_unet_poc.pth
```

</details>

## 🧰 Tech stack

| Area | Tools |
|---|---|
| 🧠 **Deep learning** | PyTorch · segmentation-models-pytorch · Albumentations |
| 🗺️ **Geospatial** | rasterio · GeoPandas · OSMnx · Shapely · STAC / COG · Nominatim |
| 🛠️ **Tooling** | Streamlit · Pydantic V2 · pytest · ruff · GitHub Actions · conda / mamba |

## 🧪 Testing

```bash
pytest tests/
ruff check src tests
```

The test suite covers config validation, spatial-split leakage prevention, zero-shift padding, ESG physics, geocoding, and U-Net forward and loss passes. CI runs both commands on every push and pull request.

## ⚠️ Limitations

> [!IMPORTANT]
> **10 m spatial resolution.** Many residential buildings span only 1–2 Sentinel-2 pixels, and roof edges blend with streets and courtyards. Predictions show coarse built-up roof density, not cadastral-grade roof polygons.

- **Regional training distribution.** Training data covers European and Mediterranean cities. Expect lower zero-shot accuracy on very different roof materials, informal settlements, snow, or arid desert environments.
- **Aggregate PV assumptions.** The ESG model uses usable roof share, local GHI, panel efficiency and performance ratio. It does not model roof tilt and azimuth from 3D LiDAR or horizon shading for individual buildings.
