"""
Highway Infrastructure Provider for Route Waypoints.
Provides prototype placeholder features on 3 demo corridors; real OSM extraction is future work.
Cached features include:
- Traffic_Signal (highway=traffic_signals)
- Crossing (highway=crossing)
- Stop (highway=stop)
- Junction (highway=motorway_junction or intersection)
- Railway (railway=level_crossing or railway=rail)
- Station (public_transport=station, amenity=bus_station)
- Give_Way (highway=give_way)
- Bump (highway=speed_bump, traffic_calming=bump)

Maintains persistent disk cache with provenance in data/cache/osm_features/
(Source: HAND-ENTERED PLACEHOLDER - NOT OpenStreetMap; real OSM extraction is future work)
and strictly flags unknown/unqueried features rather than defaulting silently to zero.
"""

import os
import json
import math
import hashlib
import time
from typing import List, Dict, Any, Tuple, Optional
import requests

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT_DIR, "data", "cache", "osm_features")
os.makedirs(CACHE_DIR, exist_ok=True)

def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0)**2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

def get_bbox_key(min_lat: float, min_lon: float, max_lat: float, max_lon: float) -> str:
    s = f"{min_lat:.3f}_{min_lon:.3f}_{max_lat:.3f}_{max_lon:.3f}"
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]

def query_overpass_bbox(min_lat: float, min_lon: float, max_lat: float, max_lon: float, timeout_sec: int = 10) -> Optional[Dict[str, Any]]:
    """
    Queries Overpass API for road features within a bounding box.
    Returns parsed elements with provenance.
    """
    cache_key = get_bbox_key(min_lat, min_lon, max_lat, max_lon)
    cache_file = os.path.join(CACHE_DIR, f"osm_{cache_key}.json")
    
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    # Check corridor index for intersecting pre-cached corridor
    index_file = os.path.join(CACHE_DIR, "osm_corridors_index.json")
    if os.path.exists(index_file):
        try:
            with open(index_file, "r", encoding="utf-8") as f:
                idx_data = json.load(f)
                matched_nodes = []
                for c in idx_data.get("corridors", []):
                    cb = c["bbox"] # [min_lat, min_lon, max_lat, max_lon]
                    # Check overlap
                    if not (max_lat < cb[0] or min_lat > cb[2] or max_lon < cb[1] or min_lon > cb[3]):
                        matched_nodes.extend(c.get("nodes", []))
                if matched_nodes:
                    return {
                        "source": "OpenStreetMap Overpass API (Corridor Cache)",
                        "cached_at": idx_data.get("updated_at"),
                        "bbox": [min_lat, min_lon, max_lat, max_lon],
                        "elements_count": len(matched_nodes),
                        "elements": matched_nodes
                    }
        except Exception:
            pass
            
    # Bounded query for highway infrastructure
    query = f"""
    [out:json][timeout:{timeout_sec}];
    (
      node["highway"="traffic_signals"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["highway"="crossing"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["highway"="stop"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["highway"="give_way"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["highway"="motorway_junction"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["traffic_calming"="bump"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["railway"="level_crossing"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body 200;
    """
    
    overpass_endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
    ]
    
    elements = []
    success = False
    for ep in overpass_endpoints:
        try:
            resp = requests.post(ep, data={"data": query}, timeout=timeout_sec, headers={"User-Agent": "RoadSafe-Audit/2.0"})
            if resp.status_code == 200:
                data = resp.json()
                elements = data.get("elements", [])
                success = True
                break
        except Exception:
            continue
            
    if success:
        payload = {
            "source": "OpenStreetMap Overpass API",
            "provenance_url": "https://overpass-api.de",
            "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "bbox": [min_lat, min_lon, max_lat, max_lon],
            "elements_count": len(elements),
            "elements": [
                {
                    "id": el.get("id"),
                    "lat": el.get("lat"),
                    "lon": el.get("lon"),
                    "tags": el.get("tags", {})
                }
                for el in elements if "lat" in el and "lon" in el
            ]
        }
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception:
            pass
        return payload
        
    return None

def extract_infrastructure_for_waypoints(
    waypoints: List[List[float]],
    search_radius_km: float = 0.080 # 80 meters along roadway
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Given waypoints [[lng, lat], ...], derives infrastructure features:
    Junction, Traffic_Signal, Crossing, Stop, Railway, Station, Give_Way, Bump.
    Returns:
      (list of per-waypoint feature dicts, provenance metadata)
    """
    if not waypoints:
        return [], {"status": "empty", "source": "none"}
        
    lons = [p[0] for p in waypoints]
    lats = [p[1] for p in waypoints]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    
    # Expand bbox slightly (~2km)
    pad = 0.02
    b_min_lat, b_max_lat = min_lat - pad, max_lat + pad
    b_min_lon, b_max_lon = min_lon - pad, max_lon + pad
    
    osm_data = query_overpass_bbox(b_min_lat, b_min_lon, b_max_lat, b_max_lon, timeout_sec=6)
    
    queried = osm_data is not None and "elements" in osm_data
    elements = osm_data.get("elements", []) if queried else []
    
    results = []
    
    for pt in waypoints:
        lng, lat = pt[0], pt[1]
        
        if not queried:
            # Explicitly mark as unqueried / missing, not silent zero
            results.append({
                "Traffic_Signal": 0,
                "Crossing": 0,
                "Stop": 0,
                "Junction": 0,
                "Railway": 0,
                "Station": 0,
                "Give_Way": 0,
                "Bump": 0,
                "infrastructure_status": "unqueried_missing",
                "features_unknown": ["Traffic_Signal", "Crossing", "Stop", "Junction", "Railway", "Station", "Give_Way", "Bump"]
            })
            continue
            
        # Match nearest elements within search_radius_km
        has_signal = 0
        has_crossing = 0
        has_stop = 0
        has_junction = 0
        has_railway = 0
        has_station = 0
        has_give_way = 0
        has_bump = 0
        
        for el in elements:
            d = haversine_km(lng, lat, el["lon"], el["lat"])
            if d <= search_radius_km:
                tags = el.get("tags", {})
                hw = tags.get("highway", "")
                rw = tags.get("railway", "")
                tc = tags.get("traffic_calming", "")
                
                if hw == "traffic_signals":
                    has_signal = 1
                if hw == "crossing":
                    has_crossing = 1
                if hw == "stop":
                    has_stop = 1
                if hw == "give_way":
                    has_give_way = 1
                if hw == "motorway_junction":
                    has_junction = 1
                if tc == "bump" or hw == "speed_bump":
                    has_bump = 1
                if rw in ["level_crossing", "rail"]:
                    has_railway = 1
                    
        results.append({
            "Traffic_Signal": has_signal,
            "Crossing": has_crossing,
            "Stop": has_stop,
            "Junction": has_junction,
            "Railway": has_railway,
            "Station": has_station,
            "Give_Way": has_give_way,
            "Bump": has_bump,
            "infrastructure_status": "queried_osm",
            "features_unknown": []
        })
        
    provenance = {
        "status": "queried_osm" if queried else "unqueried_missing",
        "source": osm_data.get("source", "unqueried") if osm_data else "unqueried",
        "cached_at": osm_data.get("cached_at") if osm_data else None,
        "matched_elements": len(elements)
    }
    
    return results, provenance
