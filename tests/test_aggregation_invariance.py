import pytest

def test_aggregation_consistency_supported_route(client):
    """
    Verifies distance-weighted aggregation consistency on a supported route under Contract 2.0.
    """
    payload = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 12,
        "month": 6,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "supported"
    metrics = data["metrics"]
    assert metrics is not None

    assert data["distance_km"] > 0
    assert 0.0 <= metrics["share_of_route_km_in_top_decile_cells"] <= 1.0
    assert 0.0 <= metrics["distance_weighted_mean_percentile"] <= 100.0
    assert data["coverage"]["support_pct"] == 1.0

    # Check segment consistency
    features = data["route"]["features"]
    assert len(features) > 0
    for f in features:
        prop = f["properties"]
        assert prop["risk_level"] in ["High", "Medium", "Low", "Unsupported"]
        if prop["impact_p_high_calibrated"] is not None:
            assert 0.0 <= prop["impact_p_high_calibrated"] <= 1.0

def test_aggregation_consistency_unsupported_route(client):
    """
    Stage 1 & 6 Regression Test under Contract 2.0:
    Unsupported routes must have metrics=None and status='unsupported'.
    Unsupported segments must never receive fake 0.0 scores or be treated as Low risk.
    """
    payload = {
        "origin": "Solapur",
        "destination": "Omerga",
        "hour": 12,
        "month": 6,
        "weather": "Clear"
    }
    resp = client.post("/api/route/analyze", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "unsupported"
    assert data["metrics"] is None
    for f in data["route"]["features"]:
        assert f["properties"]["covered"] is False
        assert f["properties"]["risk_level"] == "Unsupported"
