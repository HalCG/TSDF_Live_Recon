# Experimental: build Open3D with w64devkit (NOT officially supported by Open3D).
param(
  [string]$W64Root = "C:\Users\lee\Downloads\w64devkit",
  [string]$Tag = "v0.18.0"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Tp = Join-Path $Root "third_party"
$Src = Join-Path $Tp "Open3D"
$Build = Join-Path $Tp "open3d-build-mingw"
$Prefix = Join-Path $Tp "open3d-install"

$env:PATH = "$W64Root\bin;" + $env:PATH
$env:CC = "$W64Root\bin\gcc.exe"
$env:CXX = "$W64Root\bin\g++.exe"

New-Item -ItemType Directory -Force -Path $Tp | Out-Null

if (-not (Test-Path (Join-Path $Src "CMakeLists.txt"))) {
  $zip = Join-Path $Tp "Open3D-$Tag.zip"
  $url = "https://github.com/isl-org/Open3D/archive/refs/tags/$Tag.zip"
  Write-Host "Downloading Open3D $Tag ..."
  if (Get-Command wget.exe -ErrorAction SilentlyContinue) {
    & wget.exe -O $zip $url
  } else {
    curl.exe -L -o $zip $url
  }
  if (-not (Test-Path $zip)) { throw "download failed: $zip" }
  Write-Host "Extracting..."
  if (Test-Path $Src) { Remove-Item -Recurse -Force $Src }
  # Prefer Windows tar; PowerShell Expand-Archive is very slow on this tree.
  Push-Location $Tp
  & "$env:WINDIR\System32\tar.exe" -xf $zip
  Pop-Location
  $extracted = Get-ChildItem $Tp -Directory | Where-Object { $_.Name -like "Open3D-*" } | Select-Object -First 1
  if (-not $extracted -or -not (Test-Path (Join-Path $extracted.FullName "CMakeLists.txt"))) {
    throw "extract failed"
  }
  Rename-Item $extracted.FullName $Src
}

New-Item -ItemType Directory -Force -Path $Build | Out-Null
$toolchain = Join-Path $Root "cmake\w64devkit-toolchain.cmake"

Write-Host "Configuring Open3D (MinGW experimental)..."
cmake -S $Src -B $Build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_TOOLCHAIN_FILE="$toolchain" `
  -DCMAKE_INSTALL_PREFIX="$Prefix" `
  -DBUILD_SHARED_LIBS=ON `
  -DBUILD_PYTHON_MODULE=OFF `
  -DBUILD_EXAMPLES=OFF `
  -DBUILD_UNIT_TESTS=OFF `
  -DBUILD_BENCHMARKS=OFF `
  -DBUILD_CUDA_MODULE=OFF `
  -DBUILD_COMMON_CUDA_ARCHS=OFF `
  -DGLIBCXX_USE_CXX11_ABI=ON `
  -DUSE_SYSTEM_EIGEN3=OFF `
  -DBUILD_GUI=ON `
  -DBUILD_WEBRTC=OFF

if ($LASTEXITCODE -ne 0) {
  Write-Host ""
  Write-Host "Open3D MinGW configure failed. Open3D officially supports MSVC on Windows only."
  Write-Host "Options:"
  Write-Host "  1) Install VS 2019+ Build Tools and build Open3D with MSVC, then we cannot mix with w64devkit C++ ABI."
  Write-Host "  2) Keep using w64devkit and switch this project to a MinGW-native stack (Eigen + custom TSDF + GLFW)."
  exit $LASTEXITCODE
}

Write-Host "Building Open3D (this can take a long time)..."
cmake --build $Build --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --install $Build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Installed to $Prefix"
Write-Host "Next: .\scripts\build.ps1"
