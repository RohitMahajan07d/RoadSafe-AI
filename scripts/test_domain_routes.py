import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
os.environ["ROADSAFE_PROVIDERS"] = "fixture"
from fastapi.testclient import TestClient
from backend.main import app

def main():
    routes = [
        ("London", "Paris", "unsupported"),
        ("Paris", "Berlin", "unsupported"),
        ("Tokyo", "Sydney", "unsupported"),
        ("New York", "Boston", "supported"),
        ("Los Angeles", "Las Vegas", "supported"),
        ("Toronto", "Mexico City", ["partial", "unsupported"]),
        ("Pune", "Mumbai", "unsupported"),
        ("Dhule", "Shirpur", "unsupported"),
    ]

    with TestClient(app) as client:
        print("=== 9 DOMAIN ROUTES TEST (S6 ACCEPTANCE) ===")
        all_passed = True
        for orig, dest, expected in routes:
            resp = client.post("/api/route/analyze", json={"origin": orig, "destination": dest})
            assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
            data = resp.json()
            st = data["status"]
            cov = data["coverage"]["support_pct"]
            
            if isinstance(expected, list):
                match = st in expected
            else:
                match = (st == expected)
                
            print(f"Route: {orig:12s} -> {dest:12s} | Status: {st:11s} | Support Pct: {cov*100:5.1f}% | PASS: {match}")
            if not match:
                all_passed = False
                
            if orig == "Dhule" and dest == "Shirpur":
                rti_ev = data["evidence"]["rti_sites_within_2km"]
                print(f"  -> Dhule to Shirpur RTI Evidence: {len(rti_ev)} monitored black spots identified along NH-52")
                assert len(rti_ev) > 0, "Expected RTI sites along Dhule-Shirpur corridor"
                
        # 9. Legacy endpoint removed check (Section S6c)
        resp_leg = client.post("/api/route-risk", json={
            "origin": "New York",
            "destination": "Boston",
            "hour": 14,
            "month": 6,
            "weather": "Clear",
            "region": "auto"
        })
        print(f"\nLegacy Route-Risk Endpoint Check: HTTP {resp_leg.status_code} (Removed in S6c)")
        assert resp_leg.status_code == 404, f"Expected 404 for removed legacy endpoint, got {resp_leg.status_code}"
        
        # Test 400 validation: identical origin and destination
        resp_400 = client.post("/api/route/analyze", json={"origin": "New York", "destination": "New York"})
        print(f"Identical Origin==Dest Check: HTTP {resp_400.status_code} ({resp_400.json()['detail']})")
        assert resp_400.status_code == 400
        
        assert all_passed, "Not all domain routes passed acceptance criteria!"
        print("\nALL 9 DOMAIN ROUTE TESTS PASSED!")

if __name__ == "__main__":
    main()
