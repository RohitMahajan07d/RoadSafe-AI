#!/usr/bin/env python3
"""
RoadSafe Frontend-Backend Contract Alignment Verifier.
Scans all frontend source files in frontend/src, extracts API endpoint calls,
and verifies 100% match against docs/openapi.json.
"""

import sys
import os
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_SRC = ROOT / "frontend" / "src"
OPENAPI_JSON = ROOT / "docs" / "openapi.json"

def normalize_path(path: str, openapi_paths: set) -> str:
    """Normalize parameterized routes like /api/dashboard/national -> /api/dashboard/{category}."""
    clean = path.split("?")[0].rstrip("/")
    if clean in openapi_paths:
        return clean
    parts = clean.split("/")
    for op in openapi_paths:
        op_parts = op.rstrip("/").split("/")
        if len(parts) == len(op_parts):
            matches = True
            for p, o in zip(parts, op_parts):
                if o.startswith("{") and o.endswith("}"):
                    continue
                if p != o:
                    matches = False
                    break
            if matches:
                return op
    return clean

def main():
    print("=" * 60)
    print("RoadSafe Frontend-Backend Contract Alignment Verifier (S7)")
    print("=" * 60)

    if not OPENAPI_JSON.exists():
        print(f"ERROR: OpenAPI schema not found at {OPENAPI_JSON}")
        sys.exit(1)

    with open(OPENAPI_JSON, "r", encoding="utf-8") as f:
        schema = json.load(f)

    openapi_paths = set(schema.get("paths", {}).keys())
    print(f"Loaded {len(openapi_paths)} endpoints from docs/openapi.json.")

    api_pattern = re.compile(r"['\"`](/api/[a-zA-Z0-9_\-\/]+)(\?[^'\"`]*)?['\"`]")
    frontend_endpoints = {}

    for file_path in FRONTEND_SRC.rglob("*"):
        if file_path.suffix in [".js", ".jsx", ".ts", ".tsx"]:
            text = file_path.read_text(encoding="utf-8")
            for match in api_pattern.finditer(text):
                endpoint = match.group(1)
                rel_path = file_path.relative_to(ROOT)
                frontend_endpoints.setdefault(endpoint, []).append(str(rel_path))

    print(f"\nDiscovered {len(frontend_endpoints)} distinct endpoint calls in frontend/src:\n")

    all_matched = True
    print(f"{'Frontend Endpoint':<35} {'Mapped OpenAPI Template':<30} {'Status'}")
    print("-" * 75)

    for ep, files in sorted(frontend_endpoints.items()):
        matched_template = normalize_path(ep, openapi_paths)
        if matched_template in openapi_paths:
            status = "MATCHED (OK)"
        else:
            status = "UNMAPPED (FAIL)"
            all_matched = False
        print(f"{ep:<35} {matched_template:<30} {status}")
        for f in files:
            print(f"    called in: {f}")

    print("-" * 75)
    if all_matched:
        print("\nSUCCESS: 100% of frontend API calls match docs/openapi.json.")
        sys.exit(0)
    else:
        print("\nFAILURE: One or more frontend endpoints do not exist in the API contract!")
        sys.exit(1)

if __name__ == "__main__":
    main()
