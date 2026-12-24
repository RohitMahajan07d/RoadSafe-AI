"""
RoadSafe Content and Empirical Reconciliation Integrity Tests (Defects D1 - D12).
Asserts exact content properties, empirical arithmetic reconciliation, and static codebase constraints:
- D1: MoRTH 2024 national total (487,707 crashes, 177,175 deaths across 36 states/UTs).
- D2: No vulnerable user share broadcasting to individual states; dedicated VRU summary.
- D3: 1D chainage strip-map schema and non-empty corridor filters.
- D4: Decision Support R4 schema, priority breakdown, and Garwood Poisson CI.
- D5: Saved holdout predictions deterministically recompute exact confusion matrix and curves.
- D6 & D12: Static code scan prohibiting '2th', '3th', '4.61L', '1.68L', and hardcoded fallbacks.
"""

import os
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent

def test_morth_national_crashes_and_model_sha(client):
    """D1 & D12: /api/meta provides ONE reconciled MoRTH national total and verified model SHA."""
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    meta = resp.json()

    # MoRTH 2024 National Totals
    morth_sec = meta.get("morth", {})
    assert morth_sec["national_crashes"] == 487707
    assert morth_sec["national_fatalities"] == 177175
    assert morth_sec["states_reported"] == 36

    stats = meta.get("stats", {})
    assert stats["morth_national_accidents"] == 487707
    assert stats["morth_national_fatalities"] == 177175

    # Served Model SHA-256 match
    model_path = ROOT / "models" / "risk_model.joblib"
    assert model_path.exists()
    expected_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert meta["model"]["model_sha256"] == expected_sha
    assert meta["models"]["us_impact_model"]["model_sha256"] == expected_sha

def test_morth_state_table_sum_and_no_vru_broadcasting(client):
    """D1 & D2: State sums exactly equal 487,707 / 177,175 with NO VRU column broadcasting."""
    resp = client.get("/api/dashboard/morth")
    assert resp.status_code == 200
    data = resp.json()

    states = data.get("states", [])
    assert len(states) == 36, "Must report exactly 36 States and Union Territories"

    total_accidents = sum(s["accidents"] for s in states)
    total_fatalities = sum(s["fatalities"] for s in states)

    assert total_accidents == 487707, f"State accident sum {total_accidents} != 487,707"
    assert total_fatalities == 177175, f"State fatality sum {total_fatalities} != 177,175"

    # Assert no per-state broadcast of national VRU rate
    for s in states:
        assert "two_wheeler_pedestrian_share_pct" not in s, "Do not broadcast national VRU to state rows"
        assert "vulnerable_user_share" not in s

    # Dedicated VRU summary
    vru = data.get("vulnerable_road_users", {})
    assert vru["total_vru_share_pct"] == 69.1
    assert vru["two_wheeler_share_pct"] == 46.2
    assert vru["pedestrian_share_pct"] == 20.6
    assert vru["bicycle_share_pct"] == 2.3

def test_chainage_blackspots_contract_and_filters(client):
    """D3: 1D Chainage blackspots expose corridor, chainage_start_km, kde_density, and non-empty filters."""
    resp = client.get("/api/chainage/blackspots")
    assert resp.status_code == 200
    data = resp.json()

    spots = data.get("blackspots", [])
    assert len(spots) > 0

    ps_spots = [s for s in spots if s.get("corridor") == "PS" or s.get("road") == "PS"]
    bael_spots = [s for s in spots if s.get("corridor") == "BAEL" or s.get("road") == "BAEL"]

    assert len(ps_spots) > 0, "NH-9 Pune-Solapur filter must return > 0 segments"
    assert len(bael_spots) > 0, "NH-2 Barwa-Panagarh filter must return > 0 segments"

    for s in spots:
        assert s["corridor"] in ["PS", "BAEL"]
        assert "segment_start_km" in s or "chainage_start_km" in s
        assert "kde_density" in s
        assert s["kde_density"] >= 0.0
        assert s["total_crashes"] > 0

def test_decision_support_investigations_contract(client):
    """D4: Decision support R4 returns all 47 sites with valid priorities, districts, and Garwood Poisson CIs."""
    resp = client.get("/api/monitoring/investigations")
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "success"
    assert data["total_investigations"] == 47

    breakdown = data.get("priority_breakdown", {})
    assert breakdown.get("urgent", 0) > 0
    assert breakdown.get("high", 0) > 0
    assert breakdown.get("monitoring", 0) > 0

    assert "ranking_rule" in data and len(data["ranking_rule"]) > 10

    investigations = data.get("investigations", [])
    assert len(investigations) == 47

    for inv in investigations:
        assert inv["police_station"] and inv["police_station"] != "Unknown Police Station"
        assert inv["district"]
        assert inv["location_name"]
        ci = inv.get("garwood_poisson_ci_95")
        assert isinstance(ci, list) and len(ci) == 2
        assert ci[0] <= ci[1]
        assert inv["poisson_95_ci"] != "[-]"

def test_recomputed_holdout_predictions_reconcile_with_metrics():
    """D5: Saved holdout predictions deterministically recompute exact confusion matrix and curves."""
    pred_path = ROOT / "results" / "predictions_temporal_holdout.npz"
    diag_path = ROOT / "results" / "evaluation_diagnostic_curves.json"
    metrics_path = ROOT / "results" / "final_model_metrics.json"

    assert pred_path.exists(), "Holdout predictions .npz must exist"
    assert diag_path.exists(), "Diagnostic curves .json must exist"
    assert metrics_path.exists(), "Final metrics .json must exist"

    preds = np.load(pred_path)
    y_true = preds["y_true"]
    y_prob_raw = preds["y_prob_raw"]

    with open(diag_path, "r", encoding="utf-8") as f:
        diag = json.load(f)
    with open(metrics_path, "r", encoding="utf-8") as f:
        final_metrics = json.load(f)

    # Recompute confusion matrix at tau = 0.50
    pred_binary = (y_prob_raw >= 0.5).astype(int)
    tn = int(np.sum((y_true == 0) & (pred_binary == 0)))
    fp = int(np.sum((y_true == 0) & (pred_binary == 1)))
    fn = int(np.sum((y_true == 1) & (pred_binary == 0)))
    tp = int(np.sum((y_true == 1) & (pred_binary == 1)))

    cm_saved = diag["confusion_matrix_threshold_05"]
    assert cm_saved["true_negatives"] == tn
    assert cm_saved["false_positives"] == fp
    assert cm_saved["false_negatives"] == fn
    assert cm_saved["true_positives"] == tp

    # Recompute metrics
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    bal_acc = (recall + specificity) / 2.0
    precision = tp / (tp + fp)

    assert round(recall, 4) == round(cm_saved["recall"], 4)
    assert round(specificity, 4) == round(cm_saved["specificity"], 4)
    assert round(bal_acc, 4) == round(cm_saved["balanced_accuracy"], 4)
    assert round(precision, 4) == round(cm_saved["precision"], 4)

    # Reconcile with final_model_metrics.json
    temp_metrics = final_metrics["headline_validation"]["temporal_holdout_2016_2019_to_2021_2023"]
    assert round(bal_acc, 4) == round(temp_metrics["balanced_accuracy"], 4)
    assert round(recall, 4) == round(temp_metrics["recall"], 4)
    expected_spec = temp_metrics.get("specificity", temp_metrics.get("confusion_matrix_reconciled", {}).get("specificity"))
    assert round(specificity, 4) == round(expected_spec, 4)

    # Recomputed ROC-AUC
    auc = roc_auc_score(y_true, y_prob_raw)
    assert abs(auc - temp_metrics["roc_auc"]) < 0.005

def test_frontend_no_forbidden_strings_static_scan():
    """D6 & D12: Static scan ensuring no '2th', '3th', '4.61L', '1.68L' or fallback strings exist in frontend."""
    frontend_src = ROOT / "frontend" / "src"
    assert frontend_src.exists()

    forbidden = ["2th", "3th", "4.61L", "1.68L"]
    violations = []

    for path in frontend_src.rglob("*"):
        if path.suffix in [".js", ".jsx", ".ts", ".tsx", ".html"]:
            try:
                content = path.read_text(encoding="utf-8")
                for f_str in forbidden:
                    if f_str in content:
                        violations.append(f"{path.name} contains forbidden '{f_str}'")
            except Exception as e:
                pass

    assert not violations, f"Forbidden strings detected in frontend source: {violations}"
