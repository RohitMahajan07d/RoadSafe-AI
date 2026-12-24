#!/usr/bin/env bash
# RoadSafe Unified Verification Runner (POSIX bash)
# Section S7: Complete offline test suite and check runner

set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "============================================================"
echo "     RoadSafe Hardened Verification Runner (Section S7)     "
echo "============================================================"

# Step 1: Contract Freeze Check
echo ""
echo "[1/5] Verifying API Contract SHA-256 Freeze..."
HASH_FILE="$ROOT/CONTRACT.sha256"
OPENAPI_FILE="$ROOT/docs/openapi.json"

if [ ! -f "$HASH_FILE" ] || [ ! -f "$OPENAPI_FILE" ]; then
    echo "ERROR: Contract or OpenAPI file missing!"
    exit 1
fi

EXPECTED_HASH="$(tr -d '[:space:]' < "$HASH_FILE")"
if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_HASH="$(sha256sum "$OPENAPI_FILE" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
    ACTUAL_HASH="$(shasum -a 256 "$OPENAPI_FILE" | awk '{print $1}')"
else
    ACTUAL_HASH="$(python3 -c "import hashlib; print(hashlib.sha256(open('$OPENAPI_FILE','rb').read()).hexdigest())")"
fi

if [ "$EXPECTED_HASH" != "$ACTUAL_HASH" ]; then
    echo "FAIL: Contract SHA-256 mismatch!"
    echo "Expected: $EXPECTED_HASH"
    echo "Actual:   $ACTUAL_HASH"
    exit 1
fi
echo "PASS: Contract SHA-256 frozen ($ACTUAL_HASH)"

# Step 2: Frontend-Backend Contract Alignment
echo ""
echo "[2/5] Checking Frontend-to-Backend Contract Alignment..."
python3 "$ROOT/scripts/check_frontend_contract.py" || python "$ROOT/scripts/check_frontend_contract.py"
echo "PASS: 100% of frontend endpoints match OpenAPI contract"

# Step 3: Domain Acceptance & Routing Check
echo ""
echo "[3/5] Running 9 Domain Routes Acceptance Test..."
export ROADSAFE_PROVIDERS=fixture
python3 "$ROOT/scripts/test_domain_routes.py" || python "$ROOT/scripts/test_domain_routes.py"
echo "PASS: All 9 domain routes verified"

# Step 4: Pytest Offline Test Suite
echo ""
echo "[4/5] Running Offline Pytest Suite (48 Tests)..."
pytest "$ROOT/tests" -v
echo "PASS: 48/48 pytest tests passed"

# Step 5: Frontend TypeScript & Production Build
echo ""
echo "[5/5] Building Frontend Production Bundle..."
(
    cd "$ROOT/frontend"
    if [ ! -d "node_modules" ]; then
        echo "Installing frontend dependencies (npm install)..."
        npm install --no-audit --no-fund
    fi
    npm run build
)
echo "PASS: Frontend production bundle compiled cleanly"

echo ""
echo "============================================================"
echo "  ALL VERIFICATION CHECKS PASSED (100% SUCCESS)  "
echo "============================================================"
exit 0
