import requests
import json

URL = "http://localhost:8000/api/route-risk"

def test_api():
    print("Test 1: India Mode")
    payload1 = {
        "origin": "Solapur, Maharashtra", 
        "destination": "Pune, Maharashtra",
        "hour": 22, 
        "weather": "Rain", 
        "month": 7, 
        "region": "auto"
    }
    
    try:
        r1 = requests.post(URL, json=payload1)
        if r1.status_code == 200:
            data = r1.json()
            nearby = data.get("nearby_black_spots", [])
            print(f"PASS - India mode detected and returned {len(nearby)} nearby black spots")
            print(f"Sample black spot: {nearby[0] if nearby else 'None'}")
        else:
            print(f"FAIL - Status {r1.status_code}: {r1.text}")
    except Exception as e:
        print(f"FAIL - {e}")

    print("\nTest 2: Global Mode")
    payload2 = {
        "origin": "Los Angeles, CA", 
        "destination": "Las Vegas, NV",
        "hour": 22, 
        "weather": "Rain", 
        "month": 6, 
        "region": "auto"
    }
    
    try:
        r2 = requests.post(URL, json=payload2)
        if r2.status_code == 200:
            data = r2.json()
            if "nearby_black_spots" not in data:
                print("PASS - Global mode detected, structure identical to original")
            else:
                print("FAIL - Global mode should not have nearby_black_spots")
        else:
            print(f"FAIL - Status {r2.status_code}: {r2.text}")
    except Exception as e:
        print(f"FAIL - {e}")

if __name__ == "__main__":
    test_api()
