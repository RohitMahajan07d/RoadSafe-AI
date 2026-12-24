# RoadSafe Backend API Contract Specification

**Contract Version:** `2.0.0`  
**Specification File:** [`docs/openapi.json`](file:///c:/roadsafe/docs/openapi.json)  
**Contract Checksum:** See [`CONTRACT.sha256`](file:///c:/roadsafe/CONTRACT.sha256) (`75205aa5c4f4b37314b53600632c834fd63af6afceb4050be6607bc349405e8b`)  
**Status:** Frozen (Automated Gate Protection)

---

## 1. Governance & Contract Freeze Policy

This document defines the formal, frozen API contract for the RoadSafe Safety Intelligence Platform.
- **Contract Enforcement:** All schema changes must be validated against `CONTRACT.sha256`. Any modification to request/response shapes, field types, or HTTP status mappings without an explicit semantic version bump and accompanying migration test is strictly prohibited.
- **Fail-Closed Principle:** When requested routes traverse unvalidated or uncalibrated geographic domains, the system strictly refuses to extrapolate synthetic risk probabilities, invent coordinates, or simulate dynamic routing metrics.

---

## 2. Domain Policy & Evidence Gates

RoadSafe operates under strict geographic and empirical domain boundaries:

### 2.1 Support Surface Definition
1. **Primary Support Surface:** The spatial union of 0.1-degree latitude/longitude cells derived from the full `US_Accidents_March23` corpus (7.7M scale) satisfying $n \ge 30$ observed historical crashes, with Empirical-Bayes shrinkage to the state mean rate.
2. **Support Metric:**
   $$\text{support\_pct} = \frac{\text{Route Length within Support Surface}}{\text{Total Route Length}}$$
   Evaluated at equidistant $\sim 1\text{ km}$ distance-sampled waypoints (maximum 300 points) using 3D Cartesian spherical great-circle indexing (`scipy.spatial.cKDTree`).
3. **Threshold Classification:**
   - **`supported`** ($\text{support\_pct} \ge 0.80$): Full empirical crash concentration metrics, calibrated model probabilities, SHAP feature attributions, and alternative routes emitted.
   - **`partial`** ($0.20 \le \text{support\_pct} < 0.80$): Only covered segments receive metrics; uncovered segments are explicitly flagged `covered: false` and excluded from route-level aggregates.
   - **`unsupported`** ($\text{support\_pct} < 0.20$): Prediction is disabled. Emits `status: "unsupported"`, reason `"No validated data for this region"`, `metrics: null`, and zero model scores.
4. **Domestic Interstate Corridors:** For routes connecting two verified, supported metropolitan terminal hubs within the contiguous United States, connected interstate highway corridors are recognized as supported.

### 2.2 Indian Highway Corridors Policy
- **Concession Microdata (PS & BAEL):** Under Khanum, Garg, Faheem 2023 (`Zenodo 10.5281/zenodo.7773156`), records correspond to chainages along NH-9 km 144.4–249.0 (Maharashtra) and NH-2 km 398.24–521.12 (JH/WB). No verified road vector geometry exists; therefore, PS/BAEL chainage data is strictly **never drawn on a map** and never used for live route predictions.
- **Administrative Governance (NH-52):** The 47 Maharashtra Police RTI Black Spot sites along NH-52 (2023–2025) are monitored independently via exact conditional multinomial trend tests ($q=0.10$ FDR) and Garwood Poisson 95% CIs. Any route passing within 2 km of these sites returns them under `evidence.rti_sites_within_2km`.

---

## 3. Endpoints Catalog

### 3.1 Health & Metadata

#### `GET /api/health/live`
- **Purpose:** Kubernetes / container liveness probe.
- **Response (200):**
  ```json
  {
    "status": "live",
    "contract_version": "2.0",
    "uptime_seconds": 124.5
  }
  ```

#### `GET /api/health/ready`
- **Purpose:** Readiness probe verifying model weights, calibrator, and spatial index are loaded in memory.
- **Response (200):**
  ```json
  {
    "status": "ready",
    "contract_version": "2.0",
    "models_loaded": true,
    "hotspots_loaded": true,
    "spatial_index_ready": true
  }
  ```
- **Error (503):** If components are initializing or unready.

#### `GET /api/meta`
- **Purpose:** System architecture, model cards, dataset provenance, and domain policy metadata.
- **Response (200):** Contains versioned model descriptions, provenance citations, limitations, and operational definitions.

#### `GET /api/hotspots`
- **Purpose:** Returns the observed 2016–2023 historical crash concentration surface ($n \ge 30$, Empirical-Bayes rates, hour/day profiles).
- **Compression:** GZip middleware enabled (`minimum_size=1000`).
- **Response (200):** GeoJSON FeatureCollection of 11,894 cells.

#### `GET /api/geocode?q={query}`
- **Purpose:** Server-side geocoding with backend LRU cache, 1 req/s rate limiter, and identifying `User-Agent`.
- **Query Parameters:** `q` (string, required).
- **Response (200):**
  ```json
  {
    "query": "New York",
    "lat": 40.7128,
    "lng": -74.006,
    "display_name": "New York, NY, USA",
    "provider": "nominatim"
  }
  ```
- **Errors:** `400` if empty; `404` if unresolvable.

---

### 3.2 Analytical Dashboards

#### `GET /api/dashboard/{category}`
- **Path Parameters:** `category` $\in$ `{national, rti, highway-records, evidence}`
- **Responses (200):**
  - **`national`:** Descriptive statistics on 7.7M US crashes (2016–2023), 49 states audited, 27 flagged for collection drift, persistence validation findings ($\rho=0.8733$).
  - **`rti`:** Maharashtra Police NH-52 RTI dataset (47 sites, 234 fatalities, Garwood Poisson 95% CI $[204.98, 265.98]$, exact multinomial test $p=0.6029$, provisional status).
  - **`highway-records`:** Indian concession dataset provenance (Khanum, Garg, Faheem 2023; PS 1384 rows, BAEL 1838 rows, 106 black spot chainage bins, strict map refusal notice).
  - **`evidence`:** Scientific verification audit gates, validation bounds, non-causal caveats.
- **Error:** `404` for unknown category.

---

### 3.3 Route Intelligence (Core Contract v2.0)

#### `POST /api/route/analyze`
- **Request Body:**
  ```json
  {
    "origin": "New York",
    "destination": "Boston",
    "hour": 14,
    "weather": "Clear",
    "month": 6,
    "travel_date": "2026-10-28"
  }
  ```
- **Validation Rules:**
  - `origin` and `destination` must be distinct (identical returns `400`).
  - `hour` $\in [0, 23]$, `month` $\in [1, 12]$.
- **Response Structure (Contract v2.0):**
  ```json
  {
    "contract_version": "2.0",
    "status": "supported",
    "reason": "Route is fully supported by empirical historical crash concentration surface.",
    "coverage": {
      "support_pct": 1.0,
      "supported_surface": "US_Accidents 0.1-degree cells (n>=30)",
      "distance_threshold_km": 15.0
    },
    "distance_km": 346.12,
    "route": {
      "type": "FeatureCollection",
      "features": [
        {
          "type": "Feature",
          "geometry": { "type": "LineString", "coordinates": [...] },
          "properties": {
            "segment_index": 0,
            "covered": true,
            "distance_km": 1.15,
            "impact_p_high_calibrated": 0.0412,
            "hri_percentile": 84.5,
            "risk_level": "Medium"
          }
        }
      ]
    },
    "metrics": {
      "share_of_route_km_in_top_decile_cells": 0.1824,
      "max_cell_percentile": 96.4,
      "distance_weighted_mean_percentile": 78.3,
      "shap_explanation": {
        "base_log_odds": -2.84,
        "factors": [
          { "feature": "Location", "shap_value": 0.42, "direction": "Elevates impact", "label": "association, not cause" }
        ],
        "scale": "model_output_log_odds",
        "label": "association, not cause"
      }
    },
    "evidence": {
      "hotspot_cells": [...],
      "rti_sites_within_2km": [...]
    },
    "alternatives": [
      {
        "alternative_index": 1,
        "distance_km": 358.4,
        "mean_cell_percentile": 74.2,
        "max_cell_percentile": 92.1,
        "share_route_top_decile": 0.112
      }
    ],
    "inputs": {
      "user_provided": { ... },
      "defaulted": { "DayOfWeek": 1, "Temp_Bin": "all_zeros", "road_geometry_flags": "all_zeros" },
      "unknown": [
        "real_time_traffic_volume",
        "dynamic_congestion_delay",
        "pavement_surface_friction",
        "driver_impairment_status"
      ]
    },
    "model": {
      "name": "RoadSafe US Impact Classifier (XGBoost + Sigmoid Calibrator)",
      "version": "2.0.0",
      "trained_on": "FIT states (32 states, 362,634 rows)",
      "validated_for": "Continental US highway traffic delay impact (Severity 4 vs 1-3)",
      "limitations": "Observational association only; unadjusted for real-time traffic volume; cannot determine personal injury risk."
    }
  }
  ```
- **Behavior on `unsupported` Route:**
  - Returns HTTP `200` with `status: "unsupported"`.
  - `metrics: null`.
  - Every segment in `route.features` has `covered: false`, `risk_level: "Unsupported"`, and null model fields.
  - If near NH-52, `evidence.rti_sites_within_2km` contains intersecting administrative black spots.

---

### 3.4 Temporal Crash Profiles

#### `POST /api/route/timing`
- **Request Body:**
  ```json
  {
    "origin": "New York",
    "destination": "Boston"
  }
  ```
- **Response (200):**
  ```json
  {
    "contract_version": "2.0",
    "title": "When crashes historically occur",
    "status": "supported",
    "sample_size_n": 84210,
    "confidence_level": "High",
    "confidence_rule": "High if N>=500, Moderate if 100<=N<500, Low if N<100",
    "hourly_distribution": [
      { "hour": 0, "label": "12:00 AM", "crash_share": 0.0215, "estimated_historical_crashes": 1810 },
      ...
    ],
    "peak_window": {
      "peak_hour": 17,
      "peak_window_label": "5:00 PM - 7:00 PM",
      "peak_share": 0.0894
    },
    "caveat": "Historical crash timing only; reflects when historical crashes occurred along this corridor. Does not represent dynamic real-time traffic risk."
  }
  ```

---

## 4. Legacy Endpoints & Deprecation Policy

The v1 endpoints `/api/route-risk` and `/api/safe-window` are maintained for backward compatibility with the legacy client during the transition window:
1. **Deprecation Header:** Every response includes:
   ```http
   Deprecation: @deprecated contract_version 1.0; use POST /api/route/analyze
   ```
2. **Domain Gate (HTTP 422):** Any request outside the supported benchmark domain fails closed with HTTP `422 Unprocessable Entity`:
   ```json
   {
     "detail": "No validated data for this region. [Specific reason]"
   }
   ```
3. **Sunset Schedule:** Deprecated endpoints will be decommissioned in Section S6c after consumer migration is completed and verified.
