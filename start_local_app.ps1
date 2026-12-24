# Launch CV-31 Local Backend (FastAPI) + Web App (Next.js)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Starting CV-31 FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000"

$webCmd = if (Test-Path "$root\web\.next") { "npm run start" } else { "npm run dev" }
Write-Host "Starting CV-31 Next.js Web App ($webCmd) on http://localhost:3000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\web'; $webCmd"
Start-Sleep -Seconds 3
Start-Process "http://localhost:3000"
