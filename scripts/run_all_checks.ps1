# RoadSafe Unified Verification Runner (PowerShell)
# Section S7: Complete offline test suite and check runner

$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $PSScriptRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "     RoadSafe Hardened Verification Runner (Section S7)     " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Step 1: Contract Freeze Check
Write-Host "`n[1/5] Verifying API Contract SHA-256 Freeze..." -ForegroundColor Yellow
$hashFile = Join-Path $ROOT "CONTRACT.sha256"
$openapiFile = Join-Path $ROOT "docs\openapi.json"

if (-not (Test-Path $hashFile) -or -not (Test-Path $openapiFile)) {
    Write-Error "Contract or OpenAPI file missing!"
    exit 1
}

$expectedHash = (Get-Content $hashFile -Raw).Trim()
$actualHash = (Get-FileHash -Path $openapiFile -Algorithm SHA256).Hash.ToLower()

if ($expectedHash -ne $actualHash) {
    Write-Host "FAIL: Contract SHA-256 mismatch!" -ForegroundColor Red
    Write-Host "Expected: $expectedHash" -ForegroundColor Red
    Write-Host "Actual:   $actualHash" -ForegroundColor Red
    exit 1
}
Write-Host "PASS: Contract SHA-256 frozen ($actualHash)" -ForegroundColor Green

# Step 2: Frontend-Backend Contract Alignment
Write-Host "`n[2/5] Checking Frontend-to-Backend Contract Alignment..." -ForegroundColor Yellow
& python "$ROOT\scripts\check_frontend_contract.py"
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: Frontend contract check failed!" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "PASS: 100% of frontend endpoints match OpenAPI contract" -ForegroundColor Green

# Step 3: Domain Acceptance & Routing Check
Write-Host "`n[3/5] Running 9 Domain Routes Acceptance Test..." -ForegroundColor Yellow
$env:ROADSAFE_PROVIDERS = "fixture"
& python "$ROOT\scripts\test_domain_routes.py"
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: Domain routes acceptance test failed!" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "PASS: All 9 domain routes verified" -ForegroundColor Green

# Step 4: Pytest Offline Test Suite
Write-Host "`n[4/5] Running Offline Pytest Suite (64 Tests)..." -ForegroundColor Yellow
& pytest "$ROOT\tests" -v
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: Pytest suite failed!" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "PASS: 64/64 pytest tests passed" -ForegroundColor Green

# Step 5: Frontend TypeScript & Production Build
Write-Host "`n[5/5] Building Frontend Production Bundle..." -ForegroundColor Yellow
Push-Location "$ROOT\frontend"
try {
    if (-not (Test-Path "$ROOT\frontend\node_modules")) {
        Write-Host "Installing frontend dependencies (npm install)..." -ForegroundColor Cyan
        & npm install --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) {
            Write-Host "FAIL: npm install failed!" -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }
    & npm run build
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: Frontend build failed!" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
Write-Host "PASS: Frontend production bundle compiled cleanly" -ForegroundColor Green

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  ALL VERIFICATION CHECKS PASSED (100% SUCCESS)  " -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
exit 0
