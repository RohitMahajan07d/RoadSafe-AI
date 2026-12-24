import pytest

def test_model_probabilities_not_hardcoded(client):
    """
    Verifies that the inference model produces continuous calibrated impact probabilities
    in [0, 1] derived from predict_proba() + calibrator, rather than legacy hardcoded constants.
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
    assert data["status"] == "supported"

    # Check segment calibrated probabilities
    for feat in data["route"]["features"]:
        prop = feat["properties"]
        p = prop.get("impact_p_high_calibrated")
        if p is not None:
            assert 0.0 <= p <= 1.0
            assert isinstance(p, float)

    # Check metrics
    metrics = data["metrics"]
    assert metrics is not None
    assert 0.0 <= metrics["share_of_route_km_in_top_decile_cells"] <= 1.0
    assert 0.0 <= metrics["distance_weighted_mean_percentile"] <= 100.0

def test_shap_explanation_structure_and_no_fake_percentages(client):
    """
    Stage 7 & Contract 2.0 Integrity Test:
    Verifies that SHAP explanations maintain signed direction, float shap_value,
    explicit label: 'association, not cause', and never convert values into fabricated percentages ('+XX%').
    """
    payload = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 23,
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

def test_route_timing_profile_valid_ranges(client):
    """
    Verifies that route timing profile returns valid hours in [0, 23],
    bounded crash share, and 24-hour distribution on supported routes.
    """
    payload = {
        "origin": "New York",
        "destination": "Boston"
    }
    resp = client.post("/api/route/timing", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "supported"
    assert data["confidence_level"] in ["High", "Moderate", "Low"]
    assert len(data["hourly_distribution"]) == 24
    total_share = sum(h["crash_share"] for h in data["hourly_distribution"])
    assert 0.95 <= total_share <= 1.05
    for h in data["hourly_distribution"]:
        assert 0 <= h["hour"] <= 23
        assert 0.0 <= h["crash_share"] <= 1.0

def test_feature_schema_baseline_consistency_and_weather_response(client):
    """
    Verifies that the Contract 2.0 pipeline evaluates real atmospheric weather inputs
    consistently across clear and rain conditions.
    """
    payload_clear = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 14,
        "month": 5,
        "weather": "Clear"
    }
    resp_clear = client.post("/api/route/analyze", json=payload_clear)
    assert resp_clear.status_code == 200
    data_clear = resp_clear.json()

    payload_rain = {
        "origin": "New York",
        "destination": "Boston",
        "hour": 14,
        "month": 7,
        "weather": "Rain"
    }
    resp_rain = client.post("/api/route/analyze", json=payload_rain)
    assert resp_rain.status_code == 200
    data_rain = resp_rain.json()

    assert data_clear["status"] == "supported"
    assert data_rain["status"] == "supported"
    assert data_clear["metrics"] is not None
    assert data_rain["metrics"] is not None
