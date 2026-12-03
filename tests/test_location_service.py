from unittest.mock import MagicMock, patch

import pytest

from src.location_service import (
    MAX_SIDE_M,
    MIN_SIDE_M,
    PRESET_LOCATIONS,
    bbox_from_center,
    estimate_ghi_from_latitude,
    geocode_place,
)


def test_bbox_from_center_geometry_and_clamping():
    bbox = bbox_from_center(47.5596, 7.5886, side_length_m=1000.0)
    assert len(bbox) == 4
    lat_min, lon_min, lat_max, lon_max = bbox
    assert lat_min < 47.5596 < lat_max
    assert lon_min < 7.5886 < lon_max

    # Verify clamping to [MIN_SIDE_M, MAX_SIDE_M]
    tiny = bbox_from_center(47.5, 7.5, side_length_m=10.0)
    min_clamped = bbox_from_center(47.5, 7.5, side_length_m=MIN_SIDE_M)
    assert tiny == min_clamped

    huge = bbox_from_center(47.5, 7.5, side_length_m=50_000.0)
    max_clamped = bbox_from_center(47.5, 7.5, side_length_m=MAX_SIDE_M)
    assert huge == max_clamped


def test_bbox_invalid_coordinates():
    with pytest.raises(ValueError):
        bbox_from_center(88.0, 7.5)
    with pytest.raises(ValueError):
        bbox_from_center(47.5, 195.0)


def test_estimate_ghi_from_latitude_monotonic():
    equator = estimate_ghi_from_latitude(0.0)
    central_europe = estimate_ghi_from_latitude(47.5)
    nordic = estimate_ghi_from_latitude(60.0)
    assert equator > central_europe > nordic
    assert 1050 <= central_europe <= 1300


def test_geocode_place_mocked():
    mock_resp = MagicMock()
    mock_resp.json.return_value = [
        {"lat": "47.0502", "lon": "8.3093", "display_name": "Lucerne, Switzerland"}
    ]
    mock_resp.raise_for_status.return_value = None

    with patch("src.location_service.requests.get", return_value=mock_resp) as mocked_get:
        lat, lon, name = geocode_place("Lucerne")
        mocked_get.assert_called_once()
        assert lat == pytest.approx(47.0502)
        assert lon == pytest.approx(8.3093)
        assert "Lucerne" in name


def test_geocode_empty_and_not_found():
    with pytest.raises(ValueError):
        geocode_place("   ")

    mock_resp = MagicMock()
    mock_resp.json.return_value = []
    mock_resp.raise_for_status.return_value = None
    with patch("src.location_service.requests.get", return_value=mock_resp):
        with pytest.raises(ValueError):
            geocode_place("NonexistentAtlantis12345")


def test_preset_locations_valid():
    assert len(PRESET_LOCATIONS) >= 6
    for preset in PRESET_LOCATIONS.values():
        bbox = bbox_from_center(preset.lat, preset.lon)
        assert bbox[0] < bbox[2] and bbox[1] < bbox[3]
        assert 750 <= preset.ghi_kwh_m2 <= 2200
