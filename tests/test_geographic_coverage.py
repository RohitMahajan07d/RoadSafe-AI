import pytest

def test_india_corridors_fail_closed_gate1(client):
    """
    Stage 1 & Gate 1 Core Regression Test under Contract 2.0:
    Indian highway route-level ML predictions fail closed as 'unsupported'
    with reason documenting data integrity rules, no predictive scores, and metrics=None.
    """
    payload = {
        "origin": "Solapur",
        "destination": "Omerga",
        "hour": 22,
        "month": 7,
        "weather": "Rain"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert "No validated data for this region" in data["reason"]
    assert data["metrics"] is None

def test_supported_us_benchmark(client):
    """
    Verifies that the continental US benchmark corridor operates with full
    probabilistic severity inference under verified domain coverage.
    """
    payload = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 14,
        "month": 6,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "supported"
    assert data["coverage"]["support_pct"] == 1.0
    assert data["metrics"] is not None
    assert data["distance_km"] > 200.0

def test_unsupported_geography_paris_to_berlin(client):
    payload = {
        "origin": "Paris",
        "destination": "Berlin",
        "hour": 12,
        "month": 5,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert "No validated data for this region" in data["reason"]

def test_timing_unsupported_geography_rejected(client):
    payload = {
        "origin": "Paris",
        "destination": "Berlin"
    }
    resp = client.post("/api/route/timing", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert "No validated data for this region" in data["message"]
    assert data["timing_profile"] is None

def test_timing_india_corridor_rejected(client):
    """
    Stage 1 & 6 Regression Test: Safe departure analysis rejects unmonitored
    corridors with unsupported status rather than emitting uncalibrated advice.
    """
    payload = {
        "origin": "Solapur",
        "destination": "Omerga"
    }
    resp = client.post("/api/route/timing", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"

def test_unsupported_corridor_inside_maharashtra_pune_to_mumbai(client):
    payload = {
        "origin": "Pune",
        "destination": "Mumbai",
        "hour": 14,
        "month": 5,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert data["metrics"] is None

def test_unsupported_corridor_dhule_to_shirpur_shows_rti_evidence(client):
    """
    Dhule to Shirpur is on NH-52 in Maharashtra. Under Contract 2.0, predictive scoring
    is unsupported, but official Maharashtra Police RTI black spots are returned as evidence.
    """
    payload = {
        "origin": "Dhule",
        "destination": "Shirpur",
        "hour": 14,
        "month": 5,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert len(data["evidence"]["rti_sites_within_2km"]) > 0

def test_unknown_location_fails_closed_404(client):
    """
    Unknown locations without verified geocoding entries return HTTP 404 under Contract 2.0.
    """
    payload = {
        "origin": "Baramati, Maharashtra",
        "destination": "Akluj, Maharashtra",
        "hour": 14,
        "month": 5,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 404

    resp_t = client.post("/api/route/timing", json={
        "origin": "Baramati, Maharashtra",
        "destination": "Akluj, Maharashtra"
    })
    assert resp_t.status_code == 404

def test_inference_feature_semantics_contract(client):
    """
    Feature Semantics Gate Test under Contract 2.0:
    Verifies that route/analyze returns explicit inputs metadata documenting:
    - user_provided inputs (origin, destination, hour, weather, month)
    - defaulted (DayOfWeek 1, Temp_Bin all_zeros, road_geometry_flags all_zeros)
    - unknown (real_time_traffic_volume, dynamic_congestion_delay, etc.)
    Ensures transparent documentation of model limitations.
    """
    payload = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 14,
        "month": 5,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "inputs" in data
    inputs = data["inputs"]
    assert "user_provided" in inputs
    assert "defaulted" in inputs
    assert "unknown" in inputs
    assert inputs["defaulted"]["DayOfWeek"] == 1
    assert "real_time_traffic_volume" in inputs["unknown"]
