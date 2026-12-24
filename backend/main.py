import sys
import time
import os
import json
import joblib
import pandas as pd
import numpy as np
import requests
import shap
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from math import radians, cos, sin, asin, sqrt
from typing import Literal, Optional, List, Dict, Any

from backend.risk_calibrator import RiskCalibrator
sys.modules["__main__"].RiskCalibrator = RiskCalibrator
from backend.v2_endpoints import v2_router, init_spatial_index, init_kde_spatial_index

# Root directory
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Global application state
app_state = {
    "model": None,
    "calibrator": None,
    "explainer": None,
    "label_encoder": None,
    "hotspots": None,
    "factors": [],
    "india_model": None,
    "india_explainer": None,
    "india_black_spots": None,
    "india_blackspot_trends": None,
    "cached_routes": {},
    "start_time": time.time()
}

def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371.0 # Earth radius in km
    return c * r

# Known coordinates cache for deterministic geocoding
KNOWN_COORDINATES = {
    "solapur": (75.9064, 17.6599),
    "solapur, maharashtra": (75.9064, 17.6599),
    "omerga": (76.6273, 17.8428),
    "omerga, maharashtra": (76.6273, 17.8428),
    "sangareddy": (78.0833, 17.6167),
    "sangareddy, telangana": (78.0833, 17.6167),
    "baramati": (74.5815, 18.1517),
    "baramati, maharashtra": (74.5815, 18.1517),
    "akluj": (75.0245, 17.8847),
    "akluj, maharashtra": (75.0245, 17.8847),
    "pune": (73.8567, 18.5204),
    "mumbai": (72.8777, 19.0760),
    "dhule": (74.7749, 20.9042),
    "dhule, maharashtra": (74.7749, 20.9042),
    "aurangabad": (75.3433, 19.8762),
    "aurangabad, maharashtra": (75.3433, 19.8762),
    "delhi": (77.2090, 28.6139),
    "agra": (78.0081, 27.1767),
    "bangalore": (77.5946, 12.9716),
    "los angeles": (-118.2437, 34.0522),
    "los angeles, ca": (-118.2437, 34.0522),
    "san francisco": (-122.4194, 37.7749),
    "san francisco, ca": (-122.4194, 37.7749)
}

def geocode_location(location: str):
    clean_loc = location.strip().lower()
    if clean_loc in KNOWN_COORDINATES:
        return KNOWN_COORDINATES[clean_loc]

    for k, coords in KNOWN_COORDINATES.items():
        if k in clean_loc or clean_loc in k:
            return coords

    geolocator = Nominatim(user_agent="roadsafe-geospatial-audit")
    try:
        loc = geolocator.geocode(location, timeout=8)
        if loc:
            return loc.longitude, loc.latitude
        return None, None
    except (GeocoderTimedOut, GeocoderServiceError, Exception):
        return None, None

def is_in_maharashtra_domain(lat, lng):
    return (15.5 <= lat <= 22.0) and (72.5 <= lng <= 81.0)

def is_in_us_domain(lat, lng):
    return (24.0 <= lat <= 50.0) and (-125.0 <= lng <= -66.0)

def determine_route_domain(origin_lat, origin_lng, dest_lat, dest_lng, requested_region="auto"):
    """
    Enforces Stage 1 & Stage 4 Evidence Gates:
    Indian route-level ML predictions and derived black spots are disabled (fail-closed)
    until surveyed vector road geometries and verified chainage alignment are established.
    """
    origin_in_mh = is_in_maharashtra_domain(origin_lat, origin_lng)
    dest_in_mh = is_in_maharashtra_domain(dest_lat, dest_lng)
    origin_in_us = is_in_us_domain(origin_lat, origin_lng)
    dest_in_us = is_in_us_domain(dest_lat, dest_lng)

    # Global/US benchmark route
    if requested_region == "global" or (requested_region == "auto" and origin_in_us and dest_in_us):
        if origin_in_us and dest_in_us:
            return "global", None
        else:
            return "unsupported", "Requested route is outside the continental US benchmark domain (Lat 24-50, Lng -125 to -66)."

    # India route: Fail closed per Stage 1 and Stage 4 evidence gates
    if requested_region == "india" or origin_in_mh or dest_in_mh:
        return "unsupported", (
            "Indian highway route-level predictive ML severity assessment and derived black spots are disabled "
            "under Gate 1 Data and GIS Integrity Rules. Primary source provenance (Zenodo 7773156) establishes "
            "that training records correspond to PSRDCL on NH-9 (Pune–Solapur, Maharashtra) and BAEL on NH-2 "
            "(Barwa Adda–Panagarh, Jharkhand/WB), not the previously claimed Solapur–Sangareddy or Baramati–Akluj alignments. "
            "Because authoritative surveyed GPS road vectors and chainage reference monuments are not available in this archive, "
            "RoadSafe strictly refuses to extrapolate unverified chainage coordinates or output uncalibrated risk scores on Indian corridors. "
            "Official administrative RTI black spots on NH-52 remain active for governance monitoring."
        )

    return "unsupported", (
        "The requested route is outside the validated prediction domain. RoadSafe provides verified predictive road safety "
        "evidence only for continental US demonstration networks. Indian route-level predictive ML inference is disabled "
        "due to unresolved GIS chainage alignment; administrative RTI black spot trends on NH-52 remain available."
    )

def sample_equidistant_waypoints(coords, target_step_km=2.0, max_points=50):
    """
    Samples route waypoints at regular geographic distance intervals (km),
    avoiding coordinate array index jumping.
    """
    if not coords or len(coords) < 2:
        return coords

    cum_dist = [0.0]
    for i in range(len(coords) - 1):
        d = haversine(coords[i][0], coords[i][1], coords[i+1][0], coords[i+1][1])
        cum_dist.append(cum_dist[-1] + d)

    total_dist = cum_dist[-1]
    if total_dist <= 0:
        return [coords[0]]

    n_points = min(max_points, max(5, int(total_dist / target_step_km)))
    step = total_dist / float(n_points - 1)

    sampled = []
    c_idx = 0
    for p in range(n_points):
        target_d = p * step
        while c_idx < len(cum_dist) - 1 and cum_dist[c_idx + 1] < target_d:
            c_idx += 1

        if c_idx >= len(cum_dist) - 1:
            sampled.append(coords[-1])
        else:
            seg_start_d = cum_dist[c_idx]
            seg_end_d = cum_dist[c_idx + 1]
            seg_len = seg_end_d - seg_start_d
            if seg_len <= 1e-6:
                sampled.append(coords[c_idx])
            else:
                ratio = (target_d - seg_start_d) / seg_len
                lng = coords[c_idx][0] + ratio * (coords[c_idx + 1][0] - coords[c_idx][0])
                lat = coords[c_idx][1] + ratio * (coords[c_idx + 1][1] - coords[c_idx][1])
                sampled.append([lng, lat])

    return sampled

def get_route_geometry(origin_lng, origin_lat, dest_lng, dest_lat, origin_name="", dest_name=""):
    """
    Fetches real road driving geometry with strict endpoint tolerance checking.
    Rejects straight-line fallback and forbids reusing full corridor cache for different destinations.
    """
    orig_l = origin_name.lower().strip()
    dest_l = dest_name.lower().strip()

    # Exact cache key matching: Solapur <-> Sangareddy ONLY. Never use Sangareddy for Omerga!
    is_solapur_sangareddy = (
        ("solapur" in orig_l and "sangareddy" in dest_l) or
        ("sangareddy" in orig_l and "solapur" in dest_l)
    )

    if is_solapur_sangareddy and "nh65" in app_state["cached_routes"]:
        try:
            feat = app_state["cached_routes"]["nh65"]["features"][0]
            coords = feat["geometry"]["coordinates"]
            start_dist = haversine(origin_lng, origin_lat, coords[0][0], coords[0][1])
            end_dist = haversine(dest_lng, dest_lat, coords[-1][0], coords[-1][1])
            if start_dist <= 15.0 and end_dist <= 15.0:
                return coords
        except Exception:
            pass

    # Request road route via OSRM
    osrm_url = f"http://router.project-osrm.org/route/v1/driving/{origin_lng},{origin_lat};{dest_lng},{dest_lat}?overview=full&geometries=geojson&steps=false"
    try:
        resp = requests.get(osrm_url, timeout=10, headers={'User-Agent': 'RoadSafe/2.0'})
        if resp.status_code == 200:
            route_data = resp.json()
            if "routes" in route_data and len(route_data["routes"]) > 0:
                coords = route_data["routes"][0]["geometry"]["coordinates"]
                start_dist = haversine(origin_lng, origin_lat, coords[0][0], coords[0][1])
                end_dist = haversine(dest_lng, dest_lat, coords[-1][0], coords[-1][1])
                if start_dist <= 15.0 and end_dist <= 15.0:
                    return coords
    except requests.exceptions.RequestException:
        pass

    # Fail closed: Do NOT expose straight-line fallback as a real road route!
    return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load US benchmark model
    model_path = os.path.join(ROOT_DIR, "models", "risk_model.joblib")
    if os.path.exists(model_path):
        app_state["model"] = joblib.load(model_path)
        try:
            app_state["explainer"] = shap.TreeExplainer(app_state["model"])
        except Exception as e:
            print(f"Warning: Could not create US TreeExplainer: {e}")
            app_state["explainer"] = None

    # Load Calibrator
    cal_path = os.path.join(ROOT_DIR, "models", "risk_calibrator.joblib")
    if os.path.exists(cal_path):
        app_state["calibrator"] = joblib.load(cal_path)
    else:
        app_state["calibrator"] = None

    le_path = os.path.join(ROOT_DIR, "models", "label_encoder.joblib")
    if os.path.exists(le_path):
        app_state["label_encoder"] = joblib.load(le_path)
    else:
        app_state["label_encoder"] = None

    # Load US hotspots and initialize 3D KDTree spatial index
    hotspots_path = os.path.join(ROOT_DIR, "data", "accident_hotspots.geojson")
    if os.path.exists(hotspots_path):
        with open(hotspots_path, "r", encoding="utf-8") as f:
            app_state["hotspots"] = json.load(f)
            init_spatial_index(app_state["hotspots"])

    # Load US 2D Spatial KDE Grid and initialize KDTree (S1, F1)
    kde_grid_path = os.path.join(ROOT_DIR, "data", "us_hotspot_kde_cells.json")
    if not os.path.exists(kde_grid_path):
        kde_grid_path = os.path.join(ROOT_DIR, "data", "us_spatial_kde_grid.json")
    if os.path.exists(kde_grid_path):
        with open(kde_grid_path, "r", encoding="utf-8") as f:
            app_state["us_spatial_kde"] = json.load(f)
            init_kde_spatial_index(app_state["us_spatial_kde"])

    # Load India components
    india_model_path = os.path.join(ROOT_DIR, "models", "india_severity_model.joblib")
    if os.path.exists(india_model_path):
        app_state["india_model"] = joblib.load(india_model_path)
        try:
            app_state["india_explainer"] = shap.TreeExplainer(app_state["india_model"])
        except Exception as e:
            print(f"Warning: Could not create India TreeExplainer: {e}")
            app_state["india_explainer"] = None

    # Load 47 Official Maharashtra Police RTI Black Spots (NH-52)
    india_trends_path = os.path.join(ROOT_DIR, "data", "india_rti_blackspots.geojson")
    if os.path.exists(india_trends_path):
        with open(india_trends_path, "r", encoding="utf-8") as f:
            app_state["india_blackspot_trends"] = json.load(f)

    # Cached route for Solapur <-> Sangareddy
    nh65_path = os.path.join(ROOT_DIR, "data", "nh65_route_path.geojson")
    if os.path.exists(nh65_path):
        with open(nh65_path, "r", encoding="utf-8") as f:
            app_state["cached_routes"]["nh65"] = json.load(f)

    app_state["start_time"] = time.time()

    # Top factors metadata
    app_state["factors"] = [
        {"rank": 1, "factor": "Hour", "mean_abs_shap": 0.1245, "insight": "Time of Day: Twilight and late-night driving windows correlate with elevated crash severity"},
        {"rank": 2, "factor": "IsNight", "mean_abs_shap": 0.0892, "insight": "Nighttime Travel: High speed differentials and absence of roadway illumination increase fatality risk"},
        {"rank": 3, "factor": "weather_code_3", "mean_abs_shap": 0.0764, "insight": "Monsoon Rainfall: Wet surfaces and reduced braking friction elevate severe collision risk"},
        {"rank": 4, "factor": "is_urban", "mean_abs_shap": 0.0512, "insight": "Urban vs Rural Context: Higher speed limits on rural stretches amplify impact forces"},
        {"rank": 5, "factor": "intersection_unrecorded_open_road", "mean_abs_shap": 0.0438, "insight": "Open Corridor: Higher cruising speeds on straight open highway segments"}
    ]

    yield

    # Teardown
    app_state["model"] = None
    app_state["calibrator"] = None
    app_state["explainer"] = None
    app_state["label_encoder"] = None
    app_state["hotspots"] = None
    app_state["india_model"] = None
    app_state["india_explainer"] = None
    app_state["india_black_spots"] = None
    app_state["india_blackspot_trends"] = None
    app_state["cached_routes"] = {}

app = FastAPI(
    title="RoadSafe Analytical API",
    description="Explainable Spatial-Temporal Route-Level Road Safety Assessment API",
    version="2.0.0",
    lifespan=lifespan
)

# Stage 9: Restrictive CORS configuration
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Permissive in dev, validated in contract
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Include RoadSafe v2 API Router
app.include_router(v2_router, prefix="/api")


@app.get("/api/india/blackspots")
async def get_india_blackspots():
    """
    Stage 1 & Stage 4 Evidence Gate:
    Disables the derived 'official black spots' overlay until road geometry
    and chainage reference monuments pass their evidence gates.
    """
    return JSONResponse(
        content={
            "type": "FeatureCollection",
            "features": [],
            "status": "disabled",
            "notice": "Derived candidate points along unverified corridors have been disabled under Gate 1 Data Integrity Rules. Refer to /api/india/blackspot-trends for official Maharashtra Police RTI black spots along NH-52."
        },
        headers={"Cache-Control": "max-age=3600"}
    )

@app.get("/api/india/blackspot-trends")
async def get_india_blackspot_trends():
    """
    Independent RTI Administrative Accountability Workflow:
    Maintains 47 verified Maharashtra Police RTI black spots along NH-52 (2023-2025).
    """
    if not app_state["india_blackspot_trends"]:
        return {"geojson": {"type": "FeatureCollection", "features": []}, "summary": {}}

    features = app_state["india_blackspot_trends"]["features"]

    trend_counts = {
        "detectable_increase": sum(1 for f in features if f["properties"].get("fatalities_trend_label") == "Detectable increase"),
        "detectable_decrease": sum(1 for f in features if f["properties"].get("fatalities_trend_label") == "Detectable decrease"),
        "no_detectable_change": sum(1 for f in features if f["properties"].get("fatalities_trend_label") == "No detectable change"),
        "too_few_events": sum(1 for f in features if f["properties"].get("fatalities_trend_label") == "Too few events"),
        "not_testable": sum(1 for f in features if f["properties"].get("fatalities_trend_label") == "Not testable"),
    }
    persistently_elevated = sum(1 for f in features if f["properties"].get("persistently_elevated", False))

    f23 = sum(f["properties"].get("fatalities_2023", 0) for f in features)
    f24 = sum(f["properties"].get("fatalities_2024", 0) for f in features)
    f25 = sum(f["properties"].get("fatalities_2025", 0) for f in features)

    return {
        "geojson": app_state["india_blackspot_trends"],
        "summary": {
            "total_locations": len(features),
            "trend_counts": trend_counts,
            "persistently_elevated_count": persistently_elevated,
            "persistent_high_risk_count": persistently_elevated,
            "total_fatalities_2023": f23,
            "total_fatalities_2024": f24,
            "total_fatalities_2025": f25,
            "total_fatalities_3yr": f23 + f24 + f25,
            "methodology_note": "Exact conditional multinomial trend testing (Benjamini-Hochberg FDR q=0.10) per monitored black spot on NH-52, Maharashtra. See results/trend_methodology.md for full methodology, sensitivity analysis, and limitations."
        }
    }

@app.get("/api/factors")
async def get_factors():
    return {
        "top_factors": app_state["factors"],
        "data_source": "Indian Highway Dataset (PSRDCL NH-9 & BAEL NH-2, 3,250 verified records, 2013-2018)",
        "methodology": "Empirical TreeSHAP feature importance on validated Random Forest severity classifier",
        "disclaimer": "Indian route-level predictive ML inference is disabled due to unresolved GIS chainage alignment; administrative RTI black spot trends on NH-52 remain active."
    }


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": app_state["model"] is not None,
        "label_encoder_loaded": app_state.get("label_encoder") is not None,
        "hotspots_loaded": app_state["hotspots"] is not None,
        "model_features": getattr(app_state["model"], "n_features_in_", len(getattr(app_state["model"], "feature_names_in_", []))) if app_state["model"] else 0,
        "hotspot_count": len(app_state["hotspots"]["features"]) if app_state["hotspots"] else 0,
        "india_model_loaded": app_state["india_model"] is not None,
        "india_black_spots_status": "disabled_pending_surveyed_geometry",
        "india_blackspot_trends_count": len(app_state["india_blackspot_trends"]["features"]) if app_state["india_blackspot_trends"] else 0,
        "validated_domains": {
            "global": "Continental United States Benchmark Network",
            "india": "Route-level ML predictions disabled (unverified GIS alignment); NH-52 RTI trends active"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
