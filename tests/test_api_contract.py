import pytest

def test_health_contract(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["india_model_loaded"] is True
    assert data["india_black_spots_status"] == "disabled_pending_surveyed_geometry"
    assert data["india_blackspot_trends_count"] == 47
    assert "validated_domains" in data

def test_factors_contract(client):
    response = client.get("/api/factors")
    assert response.status_code == 200
    data = response.json()
    assert "top_factors" in data
    assert len(data["top_factors"]) >= 5
    for f in data["top_factors"]:
        assert "rank" in f
        assert "factor" in f
        assert "insight" in f
        assert "mean_abs_shap" in f
        assert isinstance(f["mean_abs_shap"], float)

def test_blackspots_contract(client):
    response = client.get("/api/india/blackspots")
    assert response.status_code == 200
    data = response.json()
    assert data["type"] == "FeatureCollection"
    assert data["status"] == "disabled"
    assert len(data["features"]) == 0
    assert "Gate 1 Data Integrity Rules" in data["notice"]

def test_blackspot_trends_contract(client):
    response = client.get("/api/india/blackspot-trends")
    assert response.status_code == 200
    data = response.json()
    assert "geojson" in data
    assert "summary" in data
    assert data["summary"]["total_locations"] == 47
    assert "trend_counts" in data["summary"]
    assert "total_fatalities_2023" in data["summary"]

def test_hotspots_contract(client):
    response = client.get("/api/hotspots")
    assert response.status_code == 200
    data = response.json()
    assert data["type"] == "FeatureCollection"

def test_route_analyze_validation_errors(client):
    # Missing required origin
    resp = client.post("/api/route/analyze", json={
        "destination": "Boston", "hour": 14, "month": 6, "weather": "Clear"
    })
    assert resp.status_code == 422

    # Invalid hour
    resp = client.post("/api/route/analyze", json={
        "origin": "New York", "destination": "Boston", "hour": 25, "month": 6, "weather": "Clear"
    })
    assert resp.status_code == 422

    # Invalid month
    resp = client.post("/api/route/analyze", json={
        "origin": "New York", "destination": "Boston", "hour": 14, "month": 13, "weather": "Clear"
    })
    assert resp.status_code == 422

def test_legacy_endpoints_return_404(client):
    # Removed legacy endpoints return 404
    resp = client.post("/api/route-risk", json={
        "origin": "New York", "destination": "Boston"
    })
    assert resp.status_code == 404

    resp_sw = client.post("/api/safe-window", json={
        "origin": "New York", "destination": "Boston"
    })
    assert resp_sw.status_code == 404
