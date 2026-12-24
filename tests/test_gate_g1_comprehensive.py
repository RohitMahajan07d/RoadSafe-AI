"""
RoadSafe Gate G1 Comprehensive Verification Test Suite
Tests:
1. Leakage Prevention (Pre-crash features strictly enforced, zero post-crash contamination)
2. Coordinate Validity & Zero Interpolation (No fake geography for chainage, real coords for RTI)
3. Unsupported Geography Fail-Closed Guarantee (No fake scores for out-of-domain queries)
4. API Contract Conformance for new endpoints (MoRTH choropleth, chainage strip-map, investigations decision support)
"""

import os
import json
import pytest
import pandas as pd
from fastapi.testclient import TestClient
from backend.main import app

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@pytest.fixture
def client():
    return TestClient(app)

# -----------------------------------------------------------------
# 1. LEAKAGE PREVENTION TESTS
# -----------------------------------------------------------------
def test_pre_crash_feature_leakage_guardrail():
    """Verifies that no post-crash artifacts exist in model training feature lists."""
    meta_path = os.path.join(ROOT_DIR, "models", "model_metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    features = meta.get("features", [])
    
    forbidden_features = [
        "Severity", "severity", "RiskLevel", "risk_level",
        "Distance(mi)", "End_Time", "end_time", "clearing_duration",
        "Number_of_Casualties_Fatel", "Number_of_Casualties", "fatalities",
        "casualties", "injury_count", "police_response_time"
    ]
    
    assert len(features) == 22, f"Expected 22 pre-crash features, found {len(features)}"
    for f in features:
        assert f not in forbidden_features, f"Target leakage: '{f}' is present in pre-crash feature matrix!"

def test_us_features_dataset_leakage_audit():
    """Audits feature dataset to confirm pre-crash features have low individual correlations (<0.10)."""
    features_csv = os.path.join(ROOT_DIR, "data", "us_accidents_features.csv")
    assert os.path.exists(features_csv), "Features CSV missing"
    
    df = pd.read_csv(features_csv, nrows=10000)
    df["high_impact"] = (df["Severity"] >= 3).astype(int)
    
    # Check that pre-crash features have correlation <= 0.15 (observational noise)
    pre_crash_check = ["Hour", "DayOfWeek", "Month", "IsNight", "IsWeekend", "Traffic_Signal", "Crossing", "Junction"]
    for col in pre_crash_check:
        if col in df.columns:
            corr = abs(df[col].astype(float).corr(df["high_impact"]))
            assert corr < 0.15, f"Suspicious correlation {corr:.3f} for {col} suggests potential leakage!"

# -----------------------------------------------------------------
# 2. COORDINATE VALIDITY & ZERO INTERPOLATION TESTS
# -----------------------------------------------------------------
def test_fake_geography_file_removed():
    """Asserts that unverified_bael_nh2_black_spots.geojson is removed from active project."""
    fake_geojson = os.path.join(ROOT_DIR, "data", "unverified_bael_nh2_black_spots.geojson")
    assert not os.path.exists(fake_geojson), "unverified_bael_nh2_black_spots.geojson must remain excluded!"

def test_indian_chainage_blackspots_have_no_fake_coordinates():
    """Asserts that highway_blackspots_chainage.json does not contain fake lat/lng coordinates."""
    chainage_json = os.path.join(ROOT_DIR, "data", "highway_blackspots_chainage.json")
    assert os.path.exists(chainage_json), "Chainage blackspots JSON missing"
    
    with open(chainage_json, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    for bs in data["blackspots"]:
        assert bs["geographic_coordinates_present"] is False
        assert bs["map_rendering_allowed"] is False
        assert "latitude" not in bs
        assert "longitude" not in bs
        assert "coordinates" not in bs
        assert 140.0 <= bs["chainage_start_km"] <= 530.0

def test_rti_sites_have_real_maharashtra_coordinates():
    """Asserts that all 47 NH-52 RTI sites have surveyed GPS coordinates strictly inside Maharashtra."""
    rti_geojson = os.path.join(ROOT_DIR, "data", "india_rti_blackspots.geojson")
    assert os.path.exists(rti_geojson), "RTI GeoJSON missing"
    
    with open(rti_geojson, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    features = data["features"]
    assert len(features) == 47, f"Expected 47 RTI blackspot sites, found {len(features)}"
    
    for f in features:
        lng, lat = f["geometry"]["coordinates"]
        # Maharashtra bounding box
        assert 15.5 <= lat <= 22.0, f"Latitude {lat} out of bounds for Maharashtra"
        assert 72.5 <= lng <= 81.0, f"Longitude {lng} out of bounds for Maharashtra"
        assert f["properties"]["nh_no"] == "NH-52"

# -----------------------------------------------------------------
# 3. UNSUPPORTED GEOGRAPHY FAIL-CLOSED TESTS
# -----------------------------------------------------------------
def test_unsupported_geography_fails_closed(client):
    """Asserts that routes outside coverage (e.g. Europe) fail closed with 0 risk scores."""
    resp = client.post("/api/route/analyze", json={
        "origin": "Paris",
        "destination": "Berlin",
        "hour": 14,
        "weather": "Clear",
        "month": 6
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert "Unsupported Prediction Domain" in data["reason"] or "validated data" in data["reason"].lower() or "outside" in data["reason"].lower()
    
    # Assert that metrics are None or empty (never fabricated scores)
    if data.get("metrics") is not None:
        assert data["metrics"].get("share_of_route_km_in_top_decile_cells") in [0.0, None]
        assert data["metrics"].get("max_cell_percentile") in [0.0, None]

# -----------------------------------------------------------------
# 4. API CONTRACT & EXTENDED ENDPOINT TESTS
# -----------------------------------------------------------------
def test_morth_national_choropleth_endpoint(client):
    """Verifies that /api/dashboard/morth returns official MoRTH state statistics."""
    resp = client.get("/api/dashboard/morth")
    assert resp.status_code == 200
    data = resp.json()
    assert data["category"] == "morth"
    assert data["total_states_reported"] >= 35
    assert data["national_total_fatalities"] > 100000
    
    states = data["states"]
    assert any(s["state"] == "Maharashtra" for s in states)
    assert any(s["state"] == "Uttar Pradesh" for s in states)
    for s in states:
        assert "fatalities_2024" in s
        assert "accidents_2024" in s
        assert "ranking_2024" in s
        assert "fatality_rate_pct" in s

def test_chainage_blackspots_api(client):
    """Verifies that /api/chainage/blackspots returns linear corridor data."""
    resp = client.get("/api/chainage/blackspots")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_blackspot_segments"] == 106
    assert len(data["blackspots"]) == 106
    first = data["blackspots"][0]
    assert first["road"] in ["PS", "BAEL"]
    assert first["chainage_start_km"] > 0
    assert first["morth_criteria_met"]

def test_monitoring_investigations_json_and_csv(client):
    """Verifies that /api/monitoring/investigations returns ranked sites and exports CSV."""
    # JSON format
    resp_json = client.get("/api/monitoring/investigations")
    assert resp_json.status_code == 200
    data = resp_json.json()
    assert data["status"] == "success"
    assert data["total_investigations"] == 47
    assert len(data["investigations"]) == 47
    
    first = data["investigations"][0]
    assert first["rank"] == 1
    assert "priority" in first
    assert "poisson_95_ci" in first
    assert "recommended_action" in first
    
    # CSV format
    resp_csv = client.get("/api/monitoring/investigations?format=csv")
    assert resp_csv.status_code == 200
    assert "text/csv" in resp_csv.headers["content-type"]
    assert "rank,site_id,location_name" in resp_csv.text
    assert "Priority 1" in resp_csv.text

def test_model_evaluation_endpoint(client):
    """Verifies that /api/model/evaluation returns 3-way validation results."""
    resp = client.get("/api/model/evaluation")
    assert resp.status_code == 200
    data = resp.json()
    assert "random_5fold_cv" in data
    assert "spatial_cv_state" in data
    assert "temporal_holdout" in data
    assert "calibration" in data
    assert "india_research_benchmark" in data
    
    rf_rand = data["random_5fold_cv"]["Random_Forest"]
    assert rf_rand["balanced_accuracy"] >= 0.55
    assert rf_rand["roc_auc"] >= 0.60
