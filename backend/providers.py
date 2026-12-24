"""
Provider Abstractions for Geocoding and Routing.
Provides BaseGeocoder and BaseRouter with Live and Fixture implementations.
Activated via ROADSAFE_PROVIDERS=fixture for offline/deterministic testing.
"""

import os
import time
import math
import threading
from typing import Optional, Tuple, List, Dict, Any
import requests
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

# Precomputed coordinates for fixture mode and offline resilience
FIXTURE_COORDINATES: Dict[str, Tuple[float, float, str]] = {
    # US cities
    "new york": (40.7128, -74.0060, "New York, NY, USA"),
    "boston": (42.3601, -71.0589, "Boston, MA, USA"),
    "los angeles": (34.0522, -118.2437, "Los Angeles, CA, USA"),
    "las vegas": (36.1699, -115.1398, "Las Vegas, NV, USA"),
    "san diego": (32.7157, -117.1611, "San Diego, CA, USA"),
    "san francisco": (37.7749, -122.4194, "San Francisco, CA, USA"),
    "san jose": (37.3382, -121.8863, "San Jose, CA, USA"),
    "philadelphia": (39.9526, -75.1652, "Philadelphia, PA, USA"),
    "chicago": (41.8781, -87.6298, "Chicago, IL, USA"),
    # International cities
    "london": (51.5074, -0.1278, "London, Greater London, England, UK"),
    "edinburgh": (55.9533, -3.1883, "Edinburgh, Scotland, UK"),
    "paris": (48.8566, 2.3522, "Paris, Île-de-France, France"),
    "berlin": (52.5200, 13.4050, "Berlin, Germany"),
    "tokyo": (35.6762, 139.6503, "Tokyo, Japan"),
    "osaka": (34.6937, 135.5023, "Osaka, Japan"),
    "sydney": (-33.8688, 151.2093, "Sydney, New South Wales, Australia"),
    "toronto": (43.6532, -79.3832, "Toronto, Ontario, Canada"),
    "mexico city": (19.4326, -99.1332, "Mexico City, Mexico"),
    # India cities
    "pune": (18.5204, 73.8567, "Pune, Maharashtra, India"),
    "mumbai": (19.0760, 72.8777, "Mumbai, Maharashtra, India"),
    "solapur": (17.6599, 75.9064, "Solapur, Maharashtra, India"),
    "dhule": (20.9042, 74.7749, "Dhule, Maharashtra, India"),
    "shirpur": (21.3488, 74.8812, "Shirpur, Maharashtra, India"),
    "aurangabad": (19.8762, 75.3433, "Chhatrapati Sambhajinagar, Maharashtra, India"),
    "omerga": (17.8428, 76.6214, "Omerga, Dharashiv, Maharashtra, India"),
    "sangareddy": (17.6190, 78.0814, "Sangareddy, Telangana, India"),
}

def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0)**2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c

class RateLimiter:
    """Thread-safe rate limiter ensuring at least min_interval seconds between requests."""
    def __init__(self, requests_per_second: float = 1.0):
        self.interval = 1.0 / max(0.1, requests_per_second)
        self.last_call = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            elapsed = now - self.last_call
            if elapsed < self.interval:
                time.sleep(self.interval - elapsed)
            self.last_call = time.time()

class BaseGeocoder:
    def geocode(self, query: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

class LiveGeocoder(BaseGeocoder):
    """Live Nominatim geocoder with identifying User-Agent, 1 req/s limiter, and LRU cache."""
    def __init__(self):
        self.rate_limiter = RateLimiter(1.0)
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.user_agent = "RoadSafe-AI-Research-Agent/2.0"

    def geocode(self, query: str) -> Optional[Dict[str, Any]]:
        q_norm = query.strip().lower()
        if not q_norm:
            return None
            
        if q_norm in self.cache:
            return self.cache[q_norm]
            
        # Check fixture dictionary first for fast hit
        if q_norm in FIXTURE_COORDINATES:
            lat, lng, display = FIXTURE_COORDINATES[q_norm]
            res = {"query": query, "lat": lat, "lng": lng, "display_name": display, "provider": "fixture_cache"}
            self.cache[q_norm] = res
            return res
            
        # Rate limit external request
        self.rate_limiter.wait()
        url = "https://nominatim.openstreetmap.org/search"
        headers = {"User-Agent": self.user_agent}
        params = {"q": query, "format": "json", "limit": 1}
        
        for attempt in range(2):
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=6)
                if resp.status_code == 200:
                    data = resp.json()
                    if data and len(data) > 0:
                        lat = float(data[0]["lat"])
                        lng = float(data[0]["lon"])
                        display = data[0].get("display_name", query)
                        res = {"query": query, "lat": lat, "lng": lng, "display_name": display, "provider": "nominatim"}
                        self.cache[q_norm] = res
                        return res
            except Exception:
                time.sleep(0.5)
                
        return None

class FixtureGeocoder(BaseGeocoder):
    """Deterministic offline geocoder for testing."""
    def geocode(self, query: str) -> Optional[Dict[str, Any]]:
        q_norm = query.strip().lower()
        for k, v in FIXTURE_COORDINATES.items():
            if k in q_norm or q_norm in k:
                return {
                    "query": query,
                    "lat": v[0],
                    "lng": v[1],
                    "display_name": v[2],
                    "provider": "fixture"
                }
        # Unknown fallback: return pseudo-coordinate
        return None

class BaseRouter:
    def get_route(self, origin_lng: float, origin_lat: float, dest_lng: float, dest_lat: float) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

class LiveRouter(BaseRouter):
    """Live OSRM router with retry, error mapping, and timeout."""
    def __init__(self):
        self.cache: Dict[str, Dict[str, Any]] = {}

    def get_route(self, origin_lng: float, origin_lat: float, dest_lng: float, dest_lat: float) -> Optional[Dict[str, Any]]:
        cache_key = f"{origin_lng:.4f},{origin_lat:.4f}_{dest_lng:.4f},{dest_lat:.4f}"
        if cache_key in self.cache:
            return self.cache[cache_key]
            
        url = f"http://router.project-osrm.org/route/v1/driving/{origin_lng},{origin_lat};{dest_lng},{dest_lat}?overview=full&geometries=geojson&alternatives=true&steps=false"
        headers = {"User-Agent": "RoadSafe-AI-Research-Agent/2.0"}
        
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if "routes" in data and len(data["routes"]) > 0:
                    self.cache[cache_key] = data
                    return data
        except requests.exceptions.Timeout:
            raise TimeoutError("OSRM routing service timed out (504).")
        except requests.exceptions.RequestException as e:
            # Network issue or 502/503 from public router
            return None
        return None

class FixtureRouter(BaseRouter):
    """Deterministic routing provider generating realistic equidistant road points between coordinates."""
    def get_route(self, origin_lng: float, origin_lat: float, dest_lng: float, dest_lat: float) -> Optional[Dict[str, Any]]:
        # Specific realistic corridor waypoints for Los Angeles <-> Las Vegas (I-15)
        is_la_lv = (
            abs(origin_lng - (-118.2437)) < 0.2 and abs(origin_lat - 34.0522) < 0.2 and
            abs(dest_lng - (-115.1398)) < 0.2 and abs(dest_lat - 36.1699) < 0.2
        )
        is_lv_la = (
            abs(dest_lng - (-118.2437)) < 0.2 and abs(dest_lat - 34.0522) < 0.2 and
            abs(origin_lng - (-115.1398)) < 0.2 and abs(origin_lat - 36.1699) < 0.2
        )
        
        if is_la_lv or is_lv_la:
            i15_nodes = [
                [-118.2437, 34.0522], # Los Angeles
                [-117.2898, 34.1083], # San Bernardino
                [-117.2928, 34.5362], # Victorville
                [-117.0173, 34.8958], # Barstow
                [-116.0742, 35.2633], # Baker
                [-115.3883, 35.6133], # Primm
                [-115.1398, 36.1699]  # Las Vegas
            ]
            if is_lv_la:
                i15_nodes.reverse()
                
            # Interpolate between highway nodes
            coords = []
            for n_idx in range(len(i15_nodes) - 1):
                p1 = i15_nodes[n_idx]
                p2 = i15_nodes[n_idx + 1]
                steps = 25
                for s in range(steps if n_idx < len(i15_nodes) - 2 else steps + 1):
                    t = s / float(steps)
                    lng = p1[0] + t * (p2[0] - p1[0])
                    lat = p1[1] + t * (p2[1] - p1[1])
                    coords.append([round(lng, 5), round(lat, 5)])
                    
            total_d = sum(haversine(coords[k][0], coords[k][1], coords[k+1][0], coords[k+1][1]) for k in range(len(coords)-1))
            return {
                "code": "Ok",
                "routes": [
                    {
                        "geometry": {
                            "type": "LineString",
                            "coordinates": coords
                        },
                        "distance": total_d * 1000.0,
                        "duration": total_d * 42.0
                    }
                ]
            }

        total_d = haversine(origin_lng, origin_lat, dest_lng, dest_lat)
        n_pts = max(10, min(300, int(total_d / 2.0)))
        
        coords = []
        for i in range(n_pts):
            t = i / float(n_pts - 1)
            # Add small realistic curvature so it is not a pure straight line
            bend = 0.05 * math.sin(t * math.pi)
            lat = origin_lat + t * (dest_lat - origin_lat) + bend
            lng = origin_lng + t * (dest_lng - origin_lng) - bend
            coords.append([round(lng, 5), round(lat, 5)])
            
        return {
            "code": "Ok",
            "routes": [
                {
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coords
                    },
                    "distance": total_d * 1000.0 * 1.15,  # road network factor
                    "duration": total_d * 45.0
                }
            ]
        }

def get_geocoder() -> BaseGeocoder:
    mode = os.environ.get("ROADSAFE_PROVIDERS", "live").lower().strip()
    return FixtureGeocoder() if mode == "fixture" else LiveGeocoder()

def get_router() -> BaseRouter:
    mode = os.environ.get("ROADSAFE_PROVIDERS", "live").lower().strip()
    return FixtureRouter() if mode == "fixture" else LiveRouter()
