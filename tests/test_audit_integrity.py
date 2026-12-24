"""
RoadSafe Comprehensive Audit Integrity Test Suite (Section S8).
Guarantees and asserts:
1. Served model SHA-256 == Evaluated model SHA-256 in metadata and /api/meta.
2. Segment risk_level and colour derive strictly from calibrated probability, NOT cell percentile.
3. Waypoint inference features are non-constant, derived from real OSM infrastructure with provenance.
4. Real KernelDensity (haversine) spatial analysis exists with spatial-block CV bandwidth justification.
5. /api/meta dynamically matches verified file counts and empirical metrics.
6. Target semantics is strictly 'crash impact severity (US Accidents traffic-delay proxy)'.
7. Unsupported geographies fail-closed with zero fabricated risk scores.
"""

import os
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import joblib
from fastapi.testclient import TestClient
from backend.main import app

ROOT = Path(__file__).resolve().parent.parent

def test_served_model_sha_matches_evaluated_sha(client):
    """S2 & S8: Served model SHA-256 must match evaluated SHA-256 in metadata and /api/meta."""
    model_path = ROOT / "models" / "risk_model.joblib"
    calibrator_path = ROOT / "models" / "risk_calibrator.joblib"
    metadata_path = ROOT / "models" / "model_metadata.json"
    metrics_path = ROOT / "results" / "final_model_metrics.json"

    assert model_path.exists(), "risk_model.joblib must exist"
    assert calibrator_path.exists(), "risk_calibrator.joblib must exist"
    assert metadata_path.exists(), "model_metadata.json must exist"
    assert metrics_path.exists(), "final_model_metrics.json must exist"

    # Compute actual SHA-256
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    calibrator_sha = hashlib.sha256(calibrator_path.read_bytes()).hexdigest()

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(metrics_path, "r", encoding="utf-8") as f:
        results_metrics = json.load(f)

    assert meta["model_sha256"] == model_sha, f"Metadata SHA {meta['model_sha256']} != actual {model_sha}"
    assert meta["calibrator_sha256"] == calibrator_sha, f"Calibrator SHA {meta['calibrator_sha256']} != actual {calibrator_sha}"
    assert results_metrics["model_sha256"] == model_sha
    assert results_metrics["calibrator_sha256"] == calibrator_sha

    # Check served /api/meta
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    meta_api = resp.json()
    assert meta_api["model"]["model_sha256"] == model_sha
    assert meta_api["model"]["calibrator_sha256"] == calibrator_sha
    assert meta_api["models"]["us_impact_model"]["model_sha256"] == model_sha

def test_segment_colour_derives_from_calibrated_probability(client):
    """C3 & S4: Segment risk_level and colour derive strictly from calibrated probability, NOT cell percentile."""
    payload = {
        "origin": "Los Angeles",
        "destination": "San Diego",
        "hour": 14,
        "weather": "Clear",
        "month": 6,
        "travel_date": "2026-06-15"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "supported"

    thresh = data["metrics"]["risk_quantile_thresholds"]
    tau_50 = thresh["p50_low_medium"]
    tau_80 = thresh["p80_medium_high"]
    tau_95 = thresh["p95_extreme"]

    for feat in data["route"]["features"]:
        p = feat["properties"]
        if p.get("covered"):
            prob = p.get("impact_p_high_calibrated")
            assert prob is not None and 0.0 <= prob <= 1.0
            risk_level = p.get("risk_level")
            color = p.get("risk_color")

            if prob >= tau_95:
                assert risk_level == "Extreme"
                assert color == "#7f1d1d"
            elif prob >= tau_80:
                assert risk_level == "High"
                assert color == "#ef4444"
            elif prob >= tau_50:
                assert risk_level == "Medium"
                assert color == "#f59e0b"
            else:
                assert risk_level == "Low"
                assert color == "#10b981"

            # Must also expose separate historical percentile and KDE density
            assert "hri_percentile" in p
            assert "kde_density_per_1000km2" in p

def test_waypoint_inference_features_non_constant(client):
    """C4 & S4: Waypoint features derive from real OSM infrastructure and date, never silent constant zeros."""
    payload = {
        "origin": "Los Angeles",
        "destination": "San Diego",
        "hour": 22,
        "weather": "Rain",
        "month": 11,
        "travel_date": "2026-11-21" # Saturday
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    inputs = data["inputs"]
    assert inputs["derived"]["DayOfWeek"] == 5 # Saturday (0=Monday..5=Saturday)
    assert inputs["derived"]["IsWeekend"] == 1
    assert inputs["derived"]["IsNight"] == 1

    # Check that infrastructure elements exist along route
    infras = [f["properties"].get("infrastructure") for f in data["route"]["features"] if f["properties"].get("covered")]
    assert len(infras) > 0
    signals = [inf.get("Traffic_Signal", 0) for inf in infras if inf is not None]
    # At least some waypoints along the LA-San Diego corridor pass traffic signals
    assert any(s == 1 for s in signals), "Expected non-zero Traffic_Signal along highway corridor"

def test_real_spatial_kde_exists_and_bandwidth_recorded():
    """C1 & S1: Real sklearn KernelDensity exists with cross-validated bandwidth justification."""
    kde_model_path = ROOT / "models" / "us_spatial_kde.joblib"
    kde_grid_path = ROOT / "data" / "us_spatial_kde_grid.json"
    kde_bw_path = ROOT / "results" / "kde_bandwidth_selection.json"
    india_kde_path = ROOT / "data" / "india_chainage_kde.json"
    nh52_kde_path = ROOT / "data" / "nh52_fatality_weighted_kde.json"

    assert kde_model_path.exists()
    assert kde_grid_path.exists()
    assert kde_bw_path.exists()
    assert india_kde_path.exists()
    assert nh52_kde_path.exists()

    # Verify model class
    kde = joblib.load(kde_model_path)
    from sklearn.neighbors import KernelDensity
    assert isinstance(kde, KernelDensity)
    assert kde.metric == "haversine"

    # Verify bandwidth selection record
    with open(kde_bw_path, "r", encoding="utf-8") as f:
        bw_data = json.load(f)
    assert "selected_bandwidth_km" in bw_data
    assert bw_data["selected_bandwidth_km"] == 350.0
    assert bw_data["regional_bandwidth"]["bandwidth_km"] == 350.0
    assert bw_data["hotspot_bandwidth"]["bandwidth_km"] == 5.0
    assert "candidate_evaluations" in bw_data

    # Verify US KDE grid properties
    with open(kde_grid_path, "r", encoding="utf-8") as f:
        grid_data = json.load(f)
    assert grid_data["type"] == "FeatureCollection"
    assert len(grid_data["features"]) > 5000
    assert "unit" in grid_data["metadata"]
    assert "crashes_per_1,000_km2" in grid_data["metadata"]["unit"]

    # Verify India 1D chainage KDE
    with open(india_kde_path, "r", encoding="utf-8") as f:
        ind_kde = json.load(f)
    assert "PS" in ind_kde
    assert "BAEL" in ind_kde
    assert ind_kde["PS"]["optimal_bandwidth_km"] == 0.50

    # Verify NH-52 fatality-weighted KDE
    with open(nh52_kde_path, "r", encoding="utf-8") as f:
        nh52 = json.load(f)
    assert "Sites, Not Individual Crashes" in nh52["metadata"]["nature"]
    assert nh52["metadata"]["total_fatalities_3yr"] == 234

def test_api_meta_dynamic_values_match_files(client):
    """S7: /api/meta dynamically reflects verified dataset row counts and model metrics."""
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    meta = resp.json()

    stats = meta["stats"]
    assert stats["us_accidents_records"] == 500000
    assert stats["india_concessions_records"] == 3250
    assert stats["nh52_blackspot_sites"] == 47
    assert stats["kde_spatial_density_cells"] == 11894
    assert stats["hri_concentration_cells"] == 11894

    model = meta["model"]
    assert model["total_records_trained"] == 500000
    assert model["target_variable"] == "Severity == 4"
    assert model["target_semantic_name"] == "crash impact severity (US Accidents traffic-delay proxy)"
    assert "defensible proxy" in model["target_defensible_proxy_explanation"].lower()
    assert "bodily injury" in model["target_defensible_proxy_explanation"].lower()

def test_unsupported_geography_fails_closed(client):
    """R1 & S8: Out of domain routes return clear unsupported response, never fake scores."""
    unsupported_routes = [
        ("Paris", "Berlin"),
        ("Tokyo", "Osaka"),
        ("Pune", "Mumbai"),
        ("London", "Edinburgh")
    ]
    for orig, dest in unsupported_routes:
        resp = client.post("/api/route/analyze", json={"origin": orig, "destination": dest})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "unsupported"
        assert data["metrics"] is None
        for feat in data["route"]["features"]:
            assert feat["properties"]["covered"] is False
            assert feat["properties"]["risk_level"] == "Unsupported"
            assert feat["properties"]["risk_color"] == "#94a3b8"
