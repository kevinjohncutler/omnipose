# Build the standalone Omnipose app for Windows, in OUT\dist\Omnipose. Needs uv (https://docs.astral.sh/uv).
#   pwsh packaging/build_win.ps1 [-Out C:\omnipose_app]
# This is the version that computes on the processor: PyPI's PyTorch for Windows has no NVIDIA support.
param([string]$Out = "$env:LOCALAPPDATA\omnipose-app-build", [string]$Uv = "uv")
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$Root = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force $Out | Out-Null
Set-Location $Out
$Python = "$Out\env\Scripts\python.exe"
if (-not (Test-Path $Python)) { & $Uv venv -q --managed-python -p 3.12 env }
$Url = "file:///" + $Root.Replace("\", "/")
& $Uv pip install -q -p $Python --reinstall-package omnipose "omnipose[gui] @ $Url" pyinstaller
& $Python -m PyInstaller --noconfirm --distpath "$Out\dist" --workpath "$Out\build" "$Root\packaging\omnipose.spec"
$Size = (Get-ChildItem "$Out\dist\Omnipose" -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
"{0:N0} MB in {1}" -f $Size, "$Out\dist\Omnipose"
