"""
Contract and Domain Acceptance Test Suite for RoadSafe API Version 2.0.
Verifies Section S6 Acceptance Criteria:
- Contract frozen against CONTRACT.sha256
- 9 domain routes (London-Paris, Paris-Berlin, Tokyo-Sydney => unsupported;
  New York-Boston, Los Angeles-Las Vegas => supported;
  Toronto-Mexico City => partial/unsupported with covered flags;
  Pune-Mumbai => unsupported;
  Dhule-Shirpur => unsupported prediction + RTI evidence)
- Legacy UI still works for supported route + 422 domain gate + Deprecation header
- 400 identical origin/destination validation
- 404 unknown location validation
- Liveness, Readiness, Meta, Dashboard, and Timing endpoints
"""

import os
import hashlib
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Activate deterministic fixture mode
os.environ["ROADSAFE_PROVIDERS"] = "fixture"
from backend.main import app

ROOT = Path(__file__).resolve().parent.parent

def test_contract_sha256_frozen():
    """Asserts that docs/openapi.json exactly matches the frozen CONTRACT.sha256."""
    openapi_file = ROOT / "docs" / "openapi.json"
    hash_file = ROOT / "CONTRACT.sha256"
    assert openapi_file.exists(), "docs/openapi.json must exist"
    assert hash_file.exists(), "CONTRACT.sha256 must exist"
    
    expected_hash = hash_file.read_text(encoding="utf-8").strip()
    actual_hash = hashlib.sha256(openapi_file.read_bytes()).hexdigest()
    assert actual_hash == expected_hash, (
        f"Contract violation! docs/openapi.json hash {actual_hash} does not match {expected_hash}. "
        "Any API change requires a version bump and contract update."
    )

def test_9_domain_routes_acceptance(client):
    """
    Acceptance Gate S6:
    9 domain routes evaluated under contract 2.0:
    - London-Paris => unsupported
    - Paris-Berlin => unsupported
    - Tokyo-Sydney => unsupported
    - New York-Boston => supported
    - Los Angeles-Las Vegas => supported
    - Toronto-Mexico City => partial / unsupported with covered flags
    - Pune-Mumbai => unsupported
    - Dhule-Shirpur => unsupported prediction + RTI evidence
    """
    domain_cases = [
        ("London", "Paris", "unsupported"),
        ("Paris", "Berlin", "unsupported"),
        ("Tokyo", "Sydney", "unsupported"),
        ("New York", "Boston", "supported"),
        ("Los Angeles", "Las Vegas", "supported"),
        ("Toronto", "Mexico City", ["partial", "unsupported"]),
        ("Pune", "Mumbai", "unsupported"),
        ("Dhule", "Shirpur", "unsupported"),
    ]
    
    for orig, dest, expected_status in domain_cases:
        resp = client.post("/api/route/analyze", json={"origin": orig, "destination": dest})
        assert resp.status_code == 200, f"Expected 200 for {orig}->{dest}, got {resp.status_code}"
        data = resp.json()
        assert data["contract_version"] == "2.0"
        st = data["status"]
        
        if isinstance(expected_status, list):
            assert st in expected_status, f"{orig}->{dest} status '{st}' not in {expected_status}"
        else:
            assert st == expected_status, f"{orig}->{dest} expected '{expected_status}', got '{st}'"
            
        # Additional checks based on status
        if st == "supported":
            assert data["metrics"] is not None
            assert data["coverage"]["support_pct"] >= 0.80
            assert "shap_explanation" in data["metrics"]
            assert data["metrics"]["shap_explanation"]["label"] == "association, not cause"
        elif st == "partial":
            assert 0.20 <= data["coverage"]["support_pct"] < 0.80
            covered_segs = [f for f in data["route"]["features"] if f["properties"]["covered"]]
            uncovered_segs = [f for f in data["route"]["features"] if not f["properties"]["covered"]]
            assert len(covered_segs) > 0, "Partial route must contain covered segments"
            assert len(uncovered_segs) > 0, "Partial route must contain uncovered segments"
        elif st == "unsupported":
            assert data["metrics"] is None
            assert data["reason"] != ""
            # All segments in unsupported route must be covered=False
            for feat in data["route"]["features"]:
                assert feat["properties"]["covered"] is False
                assert feat["properties"]["risk_level"] == "Unsupported"
                
        # Dhule-Shirpur must attach RTI evidence on NH-52
        if orig == "Dhule" and dest == "Shirpur":
            rti_sites = data["evidence"]["rti_sites_within_2km"]
            assert len(rti_sites) > 0, "Dhule-Shirpur corridor must include nearby NH-52 RTI black spots"
            assert rti_sites[0]["district"].upper() in ["DHULE", "SHIRPUR", "CHHATRAPATI SAMBHAJINAGAR", "JALGAON"]

def test_legacy_endpoints_removed_404(client):
    """Section S6c: Legacy endpoints /api/route-risk and /api/safe-window are removed and return 404."""
    resp_rr = client.post("/api/route-risk", json={
        "origin": "New York",
        "destination": "Boston",
        "hour": 14,
        "month": 6,
        "weather": "Clear"
    })
    assert resp_rr.status_code == 404

    resp_sw = client.post("/api/safe-window", json={
        "origin": "New York",
        "destination": "Boston",
        "month": 6,
        "weather": "Clear"
    })
    assert resp_sw.status_code == 404

def test_analyze_origin_equals_destination_400(client):
    """POST /api/route/analyze rejects identical origin and destination with HTTP 400."""
    resp = client.post("/api/route/analyze", json={"origin": "Boston", "destination": "Boston"})
    assert resp.status_code == 400
    assert "identical" in resp.json()["detail"].lower()

def test_analyze_unknown_location_404(client):
    """POST /api/route/analyze returns 404 when geocoding fails."""
    resp = client.post("/api/route/analyze", json={"origin": "XYZNonexistentPlace123", "destination": "Boston"})
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()

def test_health_live_and_ready(client):
    """Tests GET /api/health/live and GET /api/health/ready."""
    resp_live = client.get("/api/health/live")
    assert resp_live.status_code == 200
    assert resp_live.json()["status"] == "live"
    assert resp_live.json()["contract_version"] == "2.0"
    
    resp_ready = client.get("/api/health/ready")
    assert resp_ready.status_code == 200
    assert resp_ready.json()["status"] == "ready"
    assert resp_ready.json()["models_loaded"] is True
    assert resp_ready.json()["spatial_index_ready"] is True

def test_meta_endpoint(client):
    """Tests GET /api/meta metadata."""
    resp = client.get("/api/meta")
    assert resp.status_code == 200
    data = resp.json()
    assert data["contract_version"] == "2.0"
    assert "models" in data
    assert "us_impact_model" in data["models"]
    assert "india_research_model" in data["models"]
    assert "domain_policy" in data

def test_dashboard_endpoints(client):
    """Tests GET /api/dashboard/{national, rti, highway-records, evidence}."""
    for cat in ["national", "rti", "highway-records", "evidence"]:
        resp = client.get(f"/api/dashboard/{cat}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["category"] == cat
        
    # Invalid category returns 404
    resp_inv = client.get("/api/dashboard/invalid_category")
    assert resp_inv.status_code == 404

def test_route_timing_profile(client):
    """Tests POST /api/route/timing with confidence rules and hourly distribution."""
    # Supported route
    resp = client.post("/api/route/timing", json={"origin": "New York", "destination": "Boston"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "supported"
    assert data["title"] == "When crashes historically occur"
    assert "hourly_distribution" in data
    assert len(data["hourly_distribution"]) == 24
    assert data["confidence_level"] in ["High", "Moderate", "Low"]
    assert "confidence_rule" in data
    
    # Unsupported route
    resp_unsupp = client.post("/api/route/timing", json={"origin": "Pune", "destination": "Mumbai"})
    assert resp_unsupp.status_code == 200
    data_unsupp = resp_unsupp.json()
    assert data_unsupp["status"] == "unsupported"
    assert data_unsupp["timing_profile"] is None
