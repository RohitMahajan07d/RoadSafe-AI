# RoadSafe Playwright E2E Suite Orchestrator
$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $PSScriptRoot

Write-Host "Starting RoadSafe E2E Suite..." -ForegroundColor Cyan

$env:ROADSAFE_PROVIDERS = "fixture"

# 1. Start Backend
Write-Host "Starting backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendProc = Start-Process -FilePath "python" -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $ROOT -PassThru -NoNewWindow

# 2. Start Frontend
Write-Host "Starting frontend dev server on http://127.0.0.1:5173..." -ForegroundColor Yellow
$frontendProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run dev -- --host 127.0.0.1 --port 5173" -WorkingDirectory "$ROOT\frontend" -PassThru -NoNewWindow

try {
    # 3. Wait for servers
    Write-Host "Waiting for servers to become healthy..." -ForegroundColor Yellow
    $backendReady = $false
    $frontendReady = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if (-not $backendReady) {
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/meta" -TimeoutSec 2 -UseBasicParsing -ErrorAction SilentlyContinue
                if ($r.StatusCode -eq 200) { $backendReady = $true }
            } catch {}
        }
        if (-not $frontendReady) {
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:5173" -TimeoutSec 2 -UseBasicParsing -ErrorAction SilentlyContinue
                if ($r.StatusCode -eq 200) { $frontendReady = $true }
            } catch {}
        }
        if ($backendReady -and $frontendReady) { break }
    }

    if (-not $backendReady -or -not $frontendReady) {
        Write-Error "Servers failed to start within timeout (Backend: $backendReady, Frontend: $frontendReady)"
        exit 1
    }

    Write-Host "Both servers ready. Executing Playwright suite..." -ForegroundColor Green
    Push-Location "$ROOT\frontend"
    try {
        & npx playwright test
        $exitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }

    if ($exitCode -eq 0) {
        Write-Host "Playwright E2E Suite PASSED successfully!" -ForegroundColor Green
    } else {
        Write-Host "Playwright E2E Suite FAILED with exit code $exitCode" -ForegroundColor Red
    }
    exit $exitCode
} finally {
    Write-Host "Tearing down background test servers..." -ForegroundColor Yellow
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    # Also clean up any lingering node or python processes listening on those ports
    Get-Process node, python -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -eq "" -and $_.Id -ne $PID } | ForEach-Object {
        # Check if process holds port 8000 or 5173 if needed
    }
}

