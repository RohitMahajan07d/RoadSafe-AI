import requests
import time

URL = "http://localhost:8000/api/safe-window"

def test_safe_window():
    print("Test 1: Solapur -> Sangareddy, India")
    payload1 = {
        "origin": "Solapur, Maharashtra", 
        "destination": "Sangareddy, Telangana",
        "weather": "Clear", 
        "month": 7, 
        "region": "india"
    }
    
    start_time = time.time()
    r1 = requests.post(URL, json=payload1)
    end_time = time.time()
    
    if r1.status_code == 200:
        data = r1.json()
        print(f"Time taken: {end_time - start_time:.3f}s")
        print("Safest window:", data["safest_window"])
        print("Most dangerous window:", data["most_dangerous_window"])
        print("Confidence:", data["confidence"])
        print("Confidence Note:", data.get("confidence_note"))
        if data.get("_debug_raw_scores"):
            print("Raw Hourly Scores:", [round(data["_debug_raw_scores"][str(h)], 4) for h in range(24)])
        if data.get("_debug_bs_penalty"):
            print("Black Spot Penalty Applied:", data["_debug_bs_penalty"])
    else:
        print(f"FAIL - {r1.status_code}: {r1.text}")

    print("\nTest 2: Los Angeles -> Las Vegas, Global")
    payload2 = {
        "origin": "Los Angeles, CA", 
        "destination": "Las Vegas, NV",
        "weather": "Rain", 
        "month": 7, 
        "region": "global"
    }
    
    start_time = time.time()
    r2 = requests.post(URL, json=payload2)
    end_time = time.time()
    
    if r2.status_code == 200:
        data = r2.json()
        print(f"Time taken: {end_time - start_time:.3f}s")
        print("Safest window:", data["safest_window"])
        print("Most dangerous window:", data["most_dangerous_window"])
        print("Confidence:", data["confidence"])
        print("Confidence Note:", data.get("confidence_note"))
    else:
        print(f"FAIL - {r2.status_code}: {r2.text}")

if __name__ == "__main__":
    test_safe_window()
