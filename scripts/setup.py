import sys
import os
import subprocess
import requests

def run_setup():
    print("Starting RoadSafe setup...")
    
    # 1. Check Python version
    if sys.version_info < (3, 10):
        print("ERROR: Python 3.10 or higher is required.")
        sys.exit(1)
    print(f"Python version check passed: {sys.version.split()[0]}")
    
    # 2. Install requirements
    print("Installing ML requirements...")
    if subprocess.call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]) != 0:
        print("ERROR: Failed to install ML requirements.")
        sys.exit(1)
        
    print("Installing Backend requirements...")
    if subprocess.call([sys.executable, "-m", "pip", "install", "-r", "requirements-backend.txt"]) != 0:
        print("ERROR: Failed to install Backend requirements.")
        sys.exit(1)
        
    # 3. Verify model file exists
    if not os.path.exists("models/risk_model.joblib"):
        print("ERROR: Model file models/risk_model.joblib not found. Please run the ML pipeline first.")
        sys.exit(1)
    print("Model file verified.")
    
    # 4. Run health check
    print("Checking backend health (assuming uvicorn is running)...")
    try:
        res = requests.get("http://localhost:8000/api/health", timeout=5)
        if res.status_code == 200:
            print("Backend health check passed:", res.json())
        else:
            print(f"WARNING: Backend returned status code {res.status_code}")
    except requests.exceptions.RequestException:
        print("WARNING: Backend is not running on http://localhost:8000. Skipping health check.")
        
    print("\nRoadSafe setup complete!")

if __name__ == "__main__":
    run_setup()
