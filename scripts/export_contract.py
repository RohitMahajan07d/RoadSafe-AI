import sys
import os
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app

def main():
    schema = app.openapi()
    
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    
    openapi_path = docs_dir / "openapi.json"
    with open(openapi_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
        
    print(f"Exported OpenAPI schema to {openapi_path} ({os.path.getsize(openapi_path)} bytes)")
    
    # Compute SHA-256 hash of the exact file contents
    content = openapi_path.read_bytes()
    sha256_hash = hashlib.sha256(content).hexdigest()
    
    contract_hash_path = ROOT / "CONTRACT.sha256"
    with open(contract_hash_path, "w", encoding="utf-8") as f:
        f.write(sha256_hash + "\n")
        
    print(f"Contract SHA-256: {sha256_hash}")
    print(f"Saved hash to {contract_hash_path}")

if __name__ == "__main__":
    main()
