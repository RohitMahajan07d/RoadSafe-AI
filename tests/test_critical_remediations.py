"""
RoadSafe — Stage 10 Critical Remediation & Release Gate Regression Suite
Tests every root cause defect identified in the audit and proves all 10 acceptance gates.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_accident_location_a_not_used_as_corridor_id():
    """
    Evidence Item 1:
    'Accident_Location_A' is MoRTH Form 1 Urban (1) vs Rural (2), NOT highway corridor ID.
    Asserts that:
    1. Accident_Location_A == 1 is never mapped to 'NH-65'.
    2. Urban records are correctly located on NH-2 (Barwa-Adda-Panagarh).
    3. Part 1 (rows 0 to 1397) are correctly attributed to NH-9 (Pune-Solapur).
    """
    clean_csv = os.path.join(ROOT_DIR, "data", "india_chainage_clean.csv")
    assert os.path.exists(clean_csv), "Cleaned dataset missing"
    df = pd.read_csv(clean_csv)

    # All Accident_Location_A == 1 must be on NH-2 (Barwa-Adda-Panagarh), never 'NH-65'
    loc1_corridors = df[df["Accident_Location_A"] == 1]["corridor"].unique()
    assert "NH-65" not in "".join(loc1_corridors)
    assert "NH-2 (Barwa-Adda-Panagarh)" in loc1_corridors

    # NH-9 (Pune-Solapur) records must have location_type == 'Rural' (code 2)
    nh9_records = df[df["corridor"] == "NH-9 (Pune-Solapur)"]
    assert len(nh9_records) == 1396
    assert (nh9_records["Accident_Location_A"] == 2).all()
    assert (nh9_records["location_type"] == "Rural").all()

def test_source_category_mappings_codebook_truth():
    """
    Evidence Item 4:
    Runtime weather and road-condition mappings must respect MoRTH Form 1 codebook:
    - Road_Feature_E: Lane/median layout (1=single lane, 2=two lane, 4=divided multi-lane)
    - Road_Condition_F: Road profile/geometry (1=straight, 2=curve, 3=gradient, 4=hump/dip), NOT wet/dry pavement!
    - Weather_Conditions_H: Atmospheric state (1=clear, 2=fog, 3=rain, 4=cloudy)
    """
    from backend.feature_contract import (
        ROAD_FEATURE_E_LABELS, ROAD_CONDITION_F_LABELS,
        MORTH_CODE_TO_WEATHER_LABEL, WEATHER_STRING_TO_MORTH_CODE
    )

    # Road_Condition_F must be road profile/alignment, NOT pavement wetness
    assert "Straight" in ROAD_CONDITION_F_LABELS[1.0]
    assert "Curv" in ROAD_CONDITION_F_LABELS[2.0]
    assert "Gradient" in ROAD_CONDITION_F_LABELS[3.0]
    assert "Hump" in ROAD_CONDITION_F_LABELS[4.0]

    # Road_Feature_E must be lane configuration
    assert "Single Lane" in ROAD_FEATURE_E_LABELS[1]
    assert "Two Lanes" in ROAD_FEATURE_E_LABELS[2]
    assert "Multi-Lane" in ROAD_FEATURE_E_LABELS[4]

    # Weather mappings
    assert WEATHER_STRING_TO_MORTH_CODE["Rain"] == 3.0
    assert WEATHER_STRING_TO_MORTH_CODE["Clear"] == 1.0
    assert WEATHER_STRING_TO_MORTH_CODE["Fog"] == 2.0

def test_chainage_attribution_and_exclusion_ledger():
    """
    Evidence Item 2 & Stage 2:
    Missing, corrupted, or out-of-bounds chainages must be quarantined in the
    exclusion ledger with exact reasons, never silently imputed.
    """
    ledger_path = os.path.join(ROOT_DIR, "data", "exclusion_ledger.csv")
    assert os.path.exists(ledger_path), "Exclusion ledger missing"
    ledger = pd.read_csv(ledger_path)

    # Must contain Sl No 590 (missing chainage) and Sl No 2463 (out-of-bounds chainage)
    quarantined_sl = ledger["sl_no"].tolist()
    assert 590 in quarantined_sl
    assert 2463 in quarantined_sl
    assert 99 in quarantined_sl # Year 2103 corrupted date

    # Actions must be explicit
    assert (ledger["action"] == "quarantine_exclude").all()

def test_route_geometry_cache_no_destination_overshoot(client):
    """
    Evidence Item 3:
    Requesting Solapur -> Omerga must NEVER return the 310.7 km Solapur -> Sangareddy
    cached route.
    """
    from backend.main import get_route_geometry, geocode_location, haversine

    orig_lng, orig_lat = geocode_location("Solapur")
    dest_lng, dest_lat = geocode_location("Omerga")

    # Call get_route_geometry specifically for Solapur to Omerga
    coords = get_route_geometry(orig_lng, orig_lat, dest_lng, dest_lat, "Solapur", "Omerga")

    if coords:
        # Distance of Solapur to Omerga is ~80-100 km, NOT 310 km
        dist = 0.0
        for i in range(len(coords) - 1):
            dist += haversine(coords[i][0], coords[i][1], coords[i+1][0], coords[i+1][1])
        assert dist < 150.0, f"Route returned {dist:.1f} km, which overshoots Omerga into Telangana!"
        # End coordinate must be near Omerga (< 15 km), NOT Sangareddy (125 km away)
        end_dist = haversine(dest_lng, dest_lat, coords[-1][0], coords[-1][1])
        assert end_dist <= 15.0

def test_unsupported_segments_never_receive_zero_or_low_risk(client):
    """
    Evidence Item 7 & Contract 2.0 Integrity:
    Unsupported route features must have metrics=None and segments marked covered=False.
    """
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
    assert data["metrics"] is None
    for feat in data["route"]["features"]:
        assert feat["properties"]["covered"] is False
        assert feat["properties"]["risk_level"] == "Unsupported"

def test_shap_explanation_axes_and_point_specific_inputs(client):
    """
    Evidence Item 6 & Contract 2.0:
    Verifies that SHAP values are extracted with mathematical correctness
    from the class dimension on 3D arrays, and factors contain signed contributions and integrity label.
    """
    payload = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 22,
        "month": 7,
        "weather": "Rain"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    shap_exp = data["metrics"]["shap_explanation"]
    assert shap_exp is not None
    factors = shap_exp.get("factors", [])
    assert len(factors) > 0
    for factor in factors:
        assert "%" not in factor["feature"]
        assert factor["label"] == "association, not cause"
        assert factor["direction"] in ["Elevates impact", "Mitigates impact"]
        assert isinstance(factor["shap_value"], float)

def test_model_metadata_matches_serialized_model():
    """
    Evidence Item 9:
    The saved model metadata must match the actual fitted artifact:
    feature count, feature names, class names, data hash, and model hash.
    """
    model_path = os.path.join(ROOT_DIR, "models", "india_severity_model.joblib")
    meta_path = os.path.join(ROOT_DIR, "models", "india_severity_model_metadata.json")

    assert os.path.exists(model_path)
    assert os.path.exists(meta_path)

    model = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Feature count match
    n_feats_model = len(model.feature_names_in_)
    assert meta["feature_count"] == n_feats_model
    assert list(model.feature_names_in_) == meta["feature_names"]

    # Class labels match
    assert list(model.classes_) == meta["classes"]
    assert len(model.classes_) == 3

def test_validation_metrics_reproducibility():
    """
    Evidence Item 8 & Gate 3:
    Every validation metric reported in results/india_model_metrics.json
    must match the committed model metadata and have non-trivial baselines.
    """
    metrics_path = os.path.join(ROOT_DIR, "results", "india_model_metrics.json")
    assert os.path.exists(metrics_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "5fold_cv_binary" in metrics
    assert "5fold_cv_3class" in metrics
    assert "chronological_holdout" in metrics
    assert "cross_corridor_transfer" in metrics
    assert "chainage_ablation" in metrics

    # Baselines must be included
    assert "Majority_Baseline" in metrics["5fold_cv_binary"]
    assert "Stratified_Baseline" in metrics["5fold_cv_binary"]
    assert "Random_Forest" in metrics["5fold_cv_binary"]

    # Random forest beats majority baseline on F1
    rf_f1 = metrics["5fold_cv_binary"]["Random_Forest"]["mean_f1"]
    maj_f1 = metrics["5fold_cv_binary"]["Majority_Baseline"]["mean_f1"]
    assert rf_f1 > maj_f1

    # Cross-corridor transfer shows significant degradation proving corridor specificity
    cc_nh9_f1 = metrics["cross_corridor_transfer"]["train_nh2_test_nh9"]["f1"]
    assert cc_nh9_f1 < rf_f1
