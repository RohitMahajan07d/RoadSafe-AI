#!/usr/bin/env python3
"""
scripts/build_hotspot_kde.py
Builds Hotspot-scale 2D Kernel Density Estimation (5 km Gaussian Kernel).
Fits sklearn.neighbors.KernelDensity on all 500k crash coordinates (haversine metric).
Evaluates at the centroids of observed-crash cells in data/accident_hotspots.geojson (11,894 cells).
Converts probability density to crashes per km^2.
Saves data/us_hotspot_kde_cells.json with bandwidth, N, units, and sha256.
Sorts features ascending so hot cells are rendered on top.
"""

import sys
import os
import json
import time
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity

ROOT = Path(__file__).resolve().parent.parent
EARTH_RADIUS_KM = 6371.0088

def build_hotspot_kde():
    print("=" * 70)
    print("BUILDING HOTSPOT-SCALE KDE (5 km Bandwidth, Haversine Metric)")
    print("=" * 70)

    # 1. Load crash coordinates
    data_csv = ROOT / "data" / "us_accidents_features.csv"
    if not data_csv.exists():
        raise FileNotFoundError(f"Missing {data_csv}")

    t0 = time.time()
    df = pd.read_csv(data_csv, usecols=["Start_Lat", "Start_Lng"])
    n_total = len(df)
    coords_rad = np.radians(df[["Start_Lat", "Start_Lng"]].values)
    print(f"Loaded {n_total:,} crashes in {time.time() - t0:.2f}s")

    # 2. Fit KernelDensity with 5 km bandwidth
    bw_km = 5.0
    bw_rad = bw_km / EARTH_RADIUS_KM
    print(f"Fitting haversine KernelDensity (bw={bw_km} km / {bw_rad:.7f} rad, rtol=1e-2, ball_tree)...")
    t1 = time.time()
    kde = KernelDensity(
        metric="haversine",
        kernel="gaussian",
        bandwidth=bw_rad,
        algorithm="ball_tree",
        rtol=1e-2
    )
    kde.fit(coords_rad)
    print(f"Fit completed in {time.time() - t1:.2f}s")

    # 3. Load observed hotspot cells
    hotspots_path = ROOT / "data" / "accident_hotspots.geojson"
    if not hotspots_path.exists():
        raise FileNotFoundError(f"Missing {hotspots_path}")

    with open(hotspots_path, "r", encoding="utf-8") as f:
        hs_data = json.load(f)

    hs_features = hs_data.get("features", [])
    print(f"Loaded {len(hs_features):,} observed hotspot cells")

    # Extract coordinates: GeoJSON is [lng, lat], radians for haversine is [lat, lng]
    coords_deg = np.array([f["geometry"]["coordinates"] for f in hs_features])
    eval_rad = np.radians(np.column_stack([coords_deg[:, 1], coords_deg[:, 0]]))

    # 4. Evaluate log-density
    print("Evaluating KDE on observed cell centroids...")
    t2 = time.time()
    log_dens = kde.score_samples(eval_rad)
    print(f"Evaluation finished in {time.time() - t2:.2f}s")

    # Convert probability density per steradian to crashes per km^2
    # Probability per km^2 = exp(log_dens) / R^2
    # Expected crash density per km^2 = n_total * exp(log_dens) / R^2
    dens_per_km2 = (n_total * np.exp(log_dens)) / (EARTH_RADIUS_KM ** 2)

    # 5. Compute density quantiles: p50, p75, p90, p97
    p50, p75, p90, p97 = np.percentile(dens_per_km2, [50, 75, 90, 97])
    print(f"Density quantiles (crashes/km^2):")
    print(f"  p50 (median) = {p50:.4f}")
    print(f"  p75          = {p75:.4f}")
    print(f"  p90          = {p90:.4f}")
    print(f"  p97          = {p97:.4f}")
    print(f"  max          = {np.max(dens_per_km2):.4f}")

    features = []
    for i, f in enumerate(hs_features):
        lng, lat = f["geometry"]["coordinates"]
        props = f.get("properties", {})
        cell_id = props.get("cell_id", f"{lat:.1f}_{lng:.1f}")
        n_crashes = int(props.get("n_crashes", props.get("accident_count", 0)))
        d_val = float(dens_per_km2[i])

        if d_val >= p97:
            q_class = "p97_plus"
            color = "#b91c1c" # deep red
            opacity = 0.95
        elif d_val >= p90:
            q_class = "p90_p97"
            color = "#ef4444" # red
            opacity = 0.85
        elif d_val >= p75:
            q_class = "p75_p90"
            color = "#f97316" # orange
            opacity = 0.70
        elif d_val >= p50:
            q_class = "p50_p75"
            color = "#f59e0b" # amber
            opacity = 0.55
        else:
            q_class = "lowest"
            color = "#94a3b8" # faint slate
            opacity = 0.25

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(lng), 4), round(float(lat), 4)]
            },
            "properties": {
                "cell_id": cell_id,
                "density_crashes_per_km2": round(d_val, 4),
                "n_crashes": n_crashes,
                "bandwidth_km": bw_km,
                "quantile_class": q_class,
                "color": color,
                "opacity": opacity
            }
        })

    # F1 requirement: "draw ascending so hot cells are on top"
    features.sort(key=lambda feat: feat["properties"]["density_crashes_per_km2"])

    # Compute sha256 checksum over feature records
    feature_bytes = json.dumps(features, sort_keys=True).encode("utf-8")
    data_sha256 = hashlib.sha256(feature_bytes).hexdigest()

    payload = {
        "type": "FeatureCollection",
        "metadata": {
            "title": "RoadSafe Hotspot-scale 2D Spatial KDE",
            "methodology": "Haversine Gaussian Kernel Density Estimation (ball_tree)",
            "bandwidth_km": bw_km,
            "bandwidth_radians": round(bw_rad, 7),
            "N": n_total,
            "total_crashes_fitted": n_total,
            "units": "crashes_per_km2",
            "density_unit_label": "crashes / km²",
            "total_cells": len(features),
            "density_quantiles": {
                "p50": round(float(p50), 4),
                "p75": round(float(p75), 4),
                "p90": round(float(p90), 4),
                "p97": round(float(p97), 4),
                "max": round(float(np.max(dens_per_km2)), 4)
            },
            "legend_classes": [
                {"class": "lowest", "label": f"Lowest (< p50: < {p50:.2f} / km²)", "color": "#94a3b8", "opacity": 0.25},
                {"class": "p50_p75", "label": f"Moderate (p50–p75: {p50:.2f}–{p75:.2f} / km²)", "color": "#f59e0b", "opacity": 0.55},
                {"class": "p75_p90", "label": f"Elevated (p75–p90: {p75:.2f}–{p90:.2f} / km²)", "color": "#f97316", "opacity": 0.70},
                {"class": "p90_p97", "label": f"High (p90–p97: {p90:.2f}–{p97:.2f} / km²)", "color": "#ef4444", "opacity": 0.85},
                {"class": "p97_plus", "label": f"Severe (> p97: > {p97:.2f} / km²)", "color": "#b91c1c", "opacity": 0.95}
            ],
            "sha256": data_sha256
        },
        "features": features
    }

    out_file = ROOT / "data" / "us_hotspot_kde_cells.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    file_size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Saved {len(features):,} hotspot KDE cells to {out_file} ({file_size_mb:.2f} MB)")
    print(f"Checksum sha256: {data_sha256}")
    return payload

if __name__ == "__main__":
    build_hotspot_kde()

