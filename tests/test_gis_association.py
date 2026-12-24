import pytest
from backend.main import haversine, geocode_location, is_in_maharashtra_domain, is_in_us_domain

def test_haversine_accuracy():
    # Known distance: Solapur (17.6599, 75.9064) to Omerga (17.8428, 76.6273)
    # Approx direct distance is ~79.5 km
    dist = haversine(75.9064, 17.6599, 76.6273, 17.8428)
    assert 75.0 <= dist <= 85.0
    # Symmetrical
    assert round(dist, 4) == round(haversine(76.6273, 17.8428, 75.9064, 17.6599), 4)
    # Zero distance for identical points
    assert haversine(75.9064, 17.6599, 75.9064, 17.6599) == 0.0

def test_geocoding_cache_and_bounds():
    lng, lat = geocode_location("Solapur")
    assert lng is not None and lat is not None
    assert is_in_maharashtra_domain(lat, lng) is True
    assert is_in_us_domain(lat, lng) is False

    lng_us, lat_us = geocode_location("Los Angeles")
    assert lng_us is not None and lat_us is not None
    assert is_in_us_domain(lat_us, lng_us) is True
    assert is_in_maharashtra_domain(lat_us, lng_us) is False

def test_unsupported_segments_fail_closed_contract2(client):
    payload = {
        "origin": "Solapur",
        "destination": "Omerga",
        "hour": 14,
        "month": 6,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert "No validated data for this region" in data["reason"]
