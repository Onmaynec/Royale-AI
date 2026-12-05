# Windows 10/11 bootstrap; run from project directory using setup.bat.
# Installs published RoyaleGym (Rust simulation) and RoyaleLearn (neural PPO).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
& py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required; install it from python.org" }
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA installation failed. Check NVIDIA driver and network." }
& $python -m pip install "royalegym[all]"
if ($LASTEXITCODE -ne 0) { throw "RoyaleGym installation failed" }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Capture dependencies installation failed" }
& $python main.py doctor
if ($LASTEXITCODE -ne 0) { throw "RoyaleGym / RoyaleLearn environment not ready" }
& $python main.py roster
if ($LASTEXITCODE -ne 0) { throw "Curated deck names not recognized by installed simulator" }
& $python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed" }
Write-Host "Setup finished. Run: .venv\Scripts\python.exe main.py benchmark --matches 3"
