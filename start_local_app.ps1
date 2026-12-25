# Launch CV-31 Local Backend (FastAPI) + Web App (Next.js)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Starting CV-31 FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command", "python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000"

$webCmd = if (Test-Path (Join-Path $root "web\.next")) { "npm run start" } else { "npm run dev" }
Write-Host "Starting CV-31 Next.js Web App ($webCmd) on http://localhost:3000 ..." -ForegroundColor Green
Start-Process powershell -WorkingDirectory (Join-Path $root "web") -ArgumentList "-NoExit", "-Command", $webCmd

Write-Host "Waiting for GPU Backend (127.0.0.1:8000) to finish loading..." -ForegroundColor Yellow
for ($i = 0; $i -lt 30; $i++) {
    try {
        if ((Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 1).StatusCode -eq 200) { break }
    } catch {}
    Start-Sleep -Milliseconds 500
}
Start-Process "http://localhost:3000"
