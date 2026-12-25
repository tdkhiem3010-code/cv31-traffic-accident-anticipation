@echo off
powershell -NoProfile -ExecutionPolicy Bypass -Command "& (Join-Path (Get-Location) 'start_local_app.ps1')"
