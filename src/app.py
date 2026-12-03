import sys
from pathlib import Path

# Allow running via `streamlit run src/app.py` from either repo root or `src/`
root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.insert(0, str(root_path))

import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from src.config_schema import FullConfig, get_resolved_config  # noqa: E402
from src.dataset import compute_spatial_split_col  # noqa: E402
from src.inference import (  # noqa: E402
    compute_esg_metrics,
    compute_segmentation_metrics,
    create_overlay_image,
    create_probability_heatmap,
    extract_rgb,
    get_pixel_area_m2,
    load_and_preprocess_image,
    load_model,
    predict_probabilities,
    preprocess_raster_array,
)
from src.location_service import (  # noqa: E402
    PRESET_LOCATIONS,
    LiveSceneResult,
    bbox_from_center,
    estimate_ghi_from_latitude,
    fetch_live_scene,
    geocode_place,
)


@st.cache_resource
def load_cached_model(model_path: str, device_str: str, model_mtime: float) -> torch.nn.Module:
    _ = model_mtime
    return load_model(model_path, torch.device(device_str))


@st.cache_data
def load_bundled_basel_scene(
    image_path: str,
    mask_path: str,
    norm_factor: float,
    pad_divisor: int,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int, int], float, np.ndarray | None]:
    tensor_img, img_t, original_shape = load_and_preprocess_image(
        image_path, norm_factor, pad_divisor=pad_divisor
    )
    pixel_area_m2 = get_pixel_area_m2(image_path)

    gt_mask = None
    if Path(mask_path).is_file():
        with rasterio.open(mask_path) as src:
            gt_mask = (src.read(1) > 0).astype(np.uint8)

    return tensor_img, img_t, original_shape, pixel_area_m2, gt_mask


@st.cache_data(ttl=3600, show_spinner=False)
def load_cached_live_scene(
    location_name: str,
    bbox_tuple: tuple[float, float, float, float],
    max_cloud_cover: int,
    include_osm: bool,
    all_touched: bool,
) -> LiveSceneResult:
    return fetch_live_scene(
        location_name=location_name,
        bbox_wgs84=list(bbox_tuple),
        max_cloud_cover=max_cloud_cover,
        include_osm_ground_truth=include_osm,
        all_touched=all_touched,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_geocode(query: str) -> tuple[float, float, str]:
    return geocode_place(query)


def upscale_with_split_line(
    img_rgb: np.ndarray,
    split_col: int | None = None,
) -> np.ndarray:
    """Nearest-neighbor upscaling so 10 m Sentinel-2 pixels render crisply without blur."""
    max_dim = max(img_rgb.shape[0], img_rgb.shape[1])
    scale = max(1, min(5, 650 // max(1, max_dim)))
    upscaled = np.repeat(np.repeat(img_rgb, scale, axis=0), scale, axis=1)
    if split_col is not None and 0 < split_col < img_rgb.shape[1]:
        x_px = split_col * scale
        dash_mask = (np.arange(upscaled.shape[0]) // max(2, scale * 2)) % 2 == 0
        upscaled[dash_mask, max(0, x_px - 1) : min(upscaled.shape[1], x_px + 1)] = [250, 204, 21]
    return upscaled


def _sync_location_esg_defaults(loc_key: str, default_ghi: int, default_co2: int) -> None:
    if st.session_state.get("_last_loc_key") != loc_key:
        st.session_state["_last_loc_key"] = loc_key
        st.session_state["esg_ghi"] = default_ghi
        st.session_state["esg_co2"] = default_co2


def _select_scene_sidebar(config: FullConfig) -> dict:
    st.sidebar.header("🌍 Location Selection")
    source_mode = st.sidebar.selectbox(
        "Location Mode",
        [
            "Basel (Bundled Demo — Instant)",
            "Preset Cities (Live Cloud)",
            "Search City / Address (Live Cloud)",
            "Custom Coordinates (Live Cloud)",
        ],
        index=0,
    )

    if source_mode == "Basel (Bundled Demo — Instant)":
        _sync_location_esg_defaults(
            "bundled_basel",
            int(round(config.esg.solar_irradiance_kwh_m2)),
            int(round(config.esg.co2_intensity_kg_mwh)),
        )
        return {"is_bundled": True}

    include_osm = st.sidebar.toggle(
        "Fetch OSM Ground Truth",
        value=True,
        help="Downloads OpenStreetMap buildings on the fly to compute live zero-shot IoU & Dice.",
    )

    if source_mode == "Preset Cities (Live Cloud)":
        city_key = st.sidebar.selectbox("Select Unseen City", list(PRESET_LOCATIONS.keys()))
        side_m = st.sidebar.slider("Window Width (meters)", 800, 2000, 1200, step=200)
        preset = PRESET_LOCATIONS[city_key]
        _sync_location_esg_defaults(f"preset:{city_key}", preset.ghi_kwh_m2, preset.co2_kg_mwh)
        bbox = bbox_from_center(preset.lat, preset.lon, side_length_m=float(side_m))
        return {
            "is_bundled": False,
            "name": preset.label,
            "bbox": tuple(bbox),
            "include_osm": include_osm,
        }

    if source_mode == "Search City / Address (Live Cloud)":
        with st.sidebar.form("search_location_form"):
            query = st.text_input("City or Address", value="Lucerne, Switzerland")
            side_m = st.slider("Window Width (meters)", 800, 2000, 1200, step=200)
            submitted = st.form_submit_button("🛰️ Search & Stream Sentinel-2")
        if submitted or "custom_search_req" not in st.session_state:
            lat, lon, display_name = cached_geocode(query)
            bbox = bbox_from_center(lat, lon, side_length_m=float(side_m))
            st.session_state["custom_search_req"] = {
                "name": display_name,
                "lat": lat,
                "bbox": tuple(bbox),
            }
        saved = st.session_state["custom_search_req"]
        _sync_location_esg_defaults(
            f"search:{saved['name']}",
            estimate_ghi_from_latitude(saved["lat"]),
            int(round(config.esg.co2_intensity_kg_mwh)),
        )
        return {
            "is_bundled": False,
            "name": saved["name"],
            "bbox": saved["bbox"],
            "include_osm": include_osm,
        }

    with st.sidebar.form("coord_location_form"):
        lat_in = st.number_input("Center Latitude", -60.0, 70.0, 47.5000, step=0.01, format="%.4f")
        lon_in = st.number_input(
            "Center Longitude", -180.0, 180.0, 8.7240, step=0.01, format="%.4f"
        )
        side_m = st.slider("Window Width (meters)", 800, 2000, 1200, step=200)
        submitted = st.form_submit_button("🛰️ Stream Coordinates")
    if submitted or "custom_coord_req" not in st.session_state:
        bbox = bbox_from_center(lat_in, lon_in, side_length_m=float(side_m))
        st.session_state["custom_coord_req"] = {
            "name": f"Custom ({lat_in:.4f}°, {lon_in:.4f}°)",
            "lat": lat_in,
            "bbox": tuple(bbox),
        }
    saved = st.session_state["custom_coord_req"]
    _sync_location_esg_defaults(
        f"coord:{saved['name']}",
        estimate_ghi_from_latitude(saved["lat"]),
        int(round(config.esg.co2_intensity_kg_mwh)),
    )
    return {
        "is_bundled": False,
        "name": saved["name"],
        "bbox": saved["bbox"],
        "include_osm": include_osm,
    }


def main() -> None:
    st.set_page_config(page_title="Solar-ESG Pipeline", page_icon="🛰️", layout="wide")

    st.title("🛰️ Solar-ESG: Multi-City AI Rooftop Detection & PV Potential")
    st.markdown(
        "Live **4-band (RGB + NIR) Multi-City ResNet-34 U-Net** segmentation on 10 m "
        "Sentinel-2 imagery. Analyze the bundled Basel benchmark or stream **any custom "
        "location** directly from Cloud-Optimized GeoTIFFs."
    )

    root_dir = Path(__file__).resolve().parent.parent
    config = get_resolved_config(root_dir / "config.yaml", root_dir)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    model_mtime = Path(config.paths.model_weights).stat().st_mtime
    model = load_cached_model(config.paths.model_weights, device_str, model_mtime)

    try:
        scene_req = _select_scene_sidebar(config)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Location lookup failed: {exc}")
        return

    live_meta: LiveSceneResult | None = None
    if scene_req["is_bundled"]:
        tensor_img, img_t, original_shape, pixel_area_m2, gt_mask = load_bundled_basel_scene(
            config.paths.sentinel_image,
            config.paths.mask_image,
            config.data.normalization_factor,
            config.inference.pad_divisor,
        )
        scene_title = "Basel, Switzerland (Bundled Benchmark)"
    else:
        spinner_msg = f"Streaming Sentinel-2 COG & OSM data for {scene_req['name']}..."
        with st.spinner(spinner_msg):
            try:
                live_meta = load_cached_live_scene(
                    location_name=scene_req["name"],
                    bbox_tuple=scene_req["bbox"],
                    max_cloud_cover=config.data.max_cloud_cover,
                    include_osm=scene_req["include_osm"],
                    all_touched=config.data.all_touched,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not fetch live satellite scene: {exc}")
                return

        tensor_img, img_t, original_shape = preprocess_raster_array(
            live_meta.img_chw,
            config.data.normalization_factor,
            pad_divisor=config.inference.pad_divisor,
        )
        pixel_area_m2 = live_meta.pixel_area_m2
        gt_mask = live_meta.gt_mask
        scene_title = live_meta.location_name

    _, height, width = original_shape
    probs = predict_probabilities(
        model, tensor_img, torch.device(device_str), original_hw=(height, width)
    )

    # --- DETECTION & OVERLAY SIDEBAR ---
    st.sidebar.header("🔍 Detection & Overlay")
    overlay_options = (
        [
            "AI vs. OSM Ground Truth (TP/FP/FN)",
            "AI Prediction Only",
            "AI Probability Heatmap",
            "OSM Ground Truth Only",
            "None (Raw RGB)",
        ]
        if gt_mask is not None
        else ["AI Prediction Only", "AI Probability Heatmap", "None (Raw RGB)"]
    )
    overlay_mode = st.sidebar.selectbox("Overlay Mode", overlay_options, index=0)
    threshold = st.sidebar.slider(
        "AI Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(config.inference.threshold),
        step=0.05,
    )
    alpha = st.sidebar.slider("Overlay Opacity", 0.10, 0.90, 0.50, step=0.05)

    split_col: int | None = None
    if scene_req["is_bundled"]:
        raw_split = compute_spatial_split_col(width, config.training.val_split)
        val_pct = int(config.training.val_split * 100)
        show_split = st.sidebar.toggle(
            f"Show Train / Val Split (West {100 - val_pct}% | East {val_pct}%)",
            value=True,
        )
        split_col = raw_split if show_split else None

    # --- ESG SIDEBAR ---
    st.sidebar.header("☀️ Solar PV & ESG Physics")
    usable_pct = st.sidebar.slider(
        "Usable Roof Fraction (%)",
        min_value=10,
        max_value=60,
        value=int(round(config.esg.usable_roof_ratio * 100)),
        step=5,
        help="Share of gross footprint suitable for PV (excludes north slopes, shading, HVAC).",
    )
    irradiance = st.sidebar.slider(
        "Solar Irradiance GHI (kWh/m²/yr)",
        min_value=750,
        max_value=2200,
        key="esg_ghi",
        step=25,
    )
    efficiency_pct = st.sidebar.slider(
        "PV Module Efficiency (%)",
        min_value=12,
        max_value=26,
        value=int(round(config.esg.panel_efficiency * 100)),
        step=1,
    )
    pr_pct = st.sidebar.slider(
        "System Performance Ratio (%)",
        min_value=60,
        max_value=90,
        value=int(round(config.esg.performance_ratio * 100)),
        step=2,
    )
    co2_factor = st.sidebar.slider(
        "Grid CO₂ Intensity (kg/MWh)",
        min_value=0,
        max_value=600,
        key="esg_co2",
        step=5,
    )

    st.subheader(f"📍 {scene_title}")
    if live_meta is not None:
        area_km2 = (height * width * pixel_area_m2) / 1_000_000.0
        st.caption(
            f"📅 Sentinel-2 Date: `{live_meta.acquisition_date}` · "
            f"☁️ Cloud Cover: `{live_meta.cloud_cover:.1f}%` · "
            f"📐 Raster: `{width}×{height} px` (`{area_km2:.2f} km²`) · "
            f"🏠 OSM Polygons: `{live_meta.osm_building_count:,}`"
        )
        if live_meta.osm_warning:
            st.warning(live_meta.osm_warning)

    pred_mask = (probs >= threshold).astype(np.uint8)
    rgb = extract_rgb(img_t)

    if overlay_mode == "AI vs. OSM Ground Truth (TP/FP/FN)" and gt_mask is not None:
        vis_img = create_overlay_image(rgb, pred_mask, gt_mask=gt_mask, alpha=alpha)
    elif overlay_mode == "AI Prediction Only":
        vis_img = create_overlay_image(rgb, pred_mask, gt_mask=None, alpha=alpha)
    elif overlay_mode == "AI Probability Heatmap":
        vis_img = create_probability_heatmap(rgb, probs, alpha=alpha)
    elif overlay_mode == "OSM Ground Truth Only" and gt_mask is not None:
        vis_img = create_overlay_image(rgb, gt_mask, gt_mask=None, alpha=alpha)
    else:
        vis_img = rgb

    # Separate header row from image row so wrapping titles never misalign the two previews
    hdr_col1, hdr_col2 = st.columns(2)
    with hdr_col1:
        st.markdown("##### Satellite Image (RGB)")
    with hdr_col2:
        st.markdown(f"##### {overlay_mode}")

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(upscale_with_split_line(rgb, split_col), width="stretch")
        if split_col is not None:
            st.caption(
                f"Dashed yellow line (col {split_col}/{width}): "
                "**Left = Training Region** | **Right = Unseen Validation Region**."
            )

    with img_col2:
        st.image(upscale_with_split_line(vis_img, split_col), width="stretch")
        if overlay_mode == "AI vs. OSM Ground Truth (TP/FP/FN)":
            st.caption(
                "🟢 **True Positive** (AI & OSM roof) · "
                "🔴 **False Positive** (AI over-prediction) · "
                "🔵 **False Negative** (OSM roof missed by AI)"
            )
        elif overlay_mode == "AI Probability Heatmap":
            st.caption("Continuous U-Net sigmoid probability from 0.0 (dark) to 1.0 (bright).")

    # --- MODEL VALIDATION METRICS ---
    if gt_mask is not None:
        st.divider()
        if scene_req["is_bundled"]:
            st.subheader("🎯 AI Evaluation Metrics (Basel Unseen Validation vs. Training Split)")
            b_split = compute_spatial_split_col(width, config.training.val_split)
            val_metrics = compute_segmentation_metrics(
                pred_mask[:, b_split:], gt_mask[:, b_split:]
            )
            train_metrics = compute_segmentation_metrics(
                pred_mask[:, :b_split], gt_mask[:, :b_split]
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Held-Out Val IoU", f"{val_metrics['iou']:.1%}")
            m2.metric("Held-Out Val Dice (F1)", f"{val_metrics['dice']:.1%}")
            m3.metric(
                "Val Precision / Recall",
                f"{val_metrics['precision']:.0%} / {val_metrics['recall']:.0%}",
            )
            m4.metric("Train Split Dice (In-Sample)", f"{train_metrics['dice']:.1%}")
        else:
            st.subheader("🎯 Live Zero-Shot AI Evaluation vs. OpenStreetMap")
            live_metrics = compute_segmentation_metrics(pred_mask, gt_mask)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Zero-Shot IoU", f"{live_metrics['iou']:.1%}")
            m2.metric("Zero-Shot Dice (F1)", f"{live_metrics['dice']:.1%}")
            m3.metric("Precision", f"{live_metrics['precision']:.1%}")
            m4.metric("Recall", f"{live_metrics['recall']:.1%}")

    # --- ESG DASHBOARD ---
    st.divider()
    st.subheader("🌱 Solar Photovoltaic & ESG Potential (AI-Detected Roofs)")

    esg = compute_esg_metrics(
        mask=pred_mask,
        pixel_area_m2=pixel_area_m2,
        usable_roof_ratio=usable_pct / 100.0,
        solar_irradiance_kwh_m2=float(irradiance),
        panel_efficiency=efficiency_pct / 100.0,
        performance_ratio=pr_pct / 100.0,
        co2_intensity_kg_mwh=float(co2_factor),
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Usable PV Roof Area",
        f"{esg['usable_roof_area_m2']:,.0f} m²",
        f"of {esg['gross_roof_area_m2']:,.0f} m² gross footprint",
    )
    k2.metric("Installable PV Capacity", f"{esg['capacity_mwp']:,.2f} MWp")
    k3.metric("Annual Electricity Yield", f"{esg['annual_energy_mwh']:,.0f} MWh/yr")
    k4.metric("Avoided CO₂ Emissions", f"{esg['co2_saved_tons']:,.1f} t CO₂/yr")

    with st.expander("📐 Physics & Methodology Details"):
        detected_px = int(esg["detected_pixels"])
        usable_area = esg["usable_roof_area_m2"]
        spec_yield = esg["specific_yield_kwh_m2"]
        energy_mwh = esg["annual_energy_mwh"]
        co2_tons = esg["co2_saved_tons"]
        details_lines = [
            f"- **Geospatial Pixel Resolution:** `{pixel_area_m2:.1f} m²/pixel` "
            f"from GeoTIFF transform (`{detected_px:,}` detected building pixels).",
            f"- **Usable PV Area:** `Gross Footprint × {usable_pct}% = {usable_area:,.0f} m²` "
            "(accounts for pitch, orientation, skylights, setbacks, and shading).",
            f"- **Specific Electrical Yield:** `{irradiance} kWh/m²/yr × {efficiency_pct}% eff "
            f"× {pr_pct}% PR = {spec_yield:.1f} kWh_el/m²/yr`.",
            f"- **Annual Generation:** `({usable_area:,.0f} m² × {spec_yield:.1f} kWh/m²/yr) "
            f"/ 1,000 = {energy_mwh:,.1f} MWh/yr`.",
            f"- **Avoided CO₂:** `{energy_mwh:,.1f} MWh/yr × {co2_factor} kg CO₂/MWh "
            f"/ 1,000 = {co2_tons:,.1f} Tons CO₂/yr`.",
        ]
        st.markdown("\n".join(details_lines))

        export_csv = (
            "Location,Detected_Pixels,Pixel_Area_m2,Gross_Roof_Area_m2,Usable_Roof_Area_m2,"
            "Capacity_MWp,Annual_Energy_MWh,CO2_Saved_Tons\n"
            f"\"{scene_title}\",{detected_px},{pixel_area_m2:.2f},"
            f"{esg['gross_roof_area_m2']:.1f},{usable_area:.1f},"
            f"{esg['capacity_mwp']:.3f},{energy_mwh:.2f},{co2_tons:.2f}\n"
        )
        st.download_button(
            "📥 Export ESG Summary (CSV)",
            data=export_csv,
            file_name="esg_metrics_export.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
