param(
  [string]$W64Root = "C:\Users\lee\Downloads\w64devkit",
  [string]$Config = "Release",
  [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path "$W64Root\bin\g++.exe")) {
  throw "w64devkit not found: $W64Root"
}

$env:PATH = "$W64Root\bin;" + $env:PATH
$env:CC = "$W64Root\bin\gcc.exe"
$env:CXX = "$W64Root\bin\g++.exe"
$env:W64DEVKIT_HOME = $W64Root

Write-Host "Compiler: $(& g++ --version | Select-Object -First 1)"
Write-Host "CMake:    $(& cmake --version | Select-Object -First 1)"

# Sanity deps
foreach ($p in @(
  "$Root\third_party\eigen-3.4.0\Eigen\Core",
  "$Root\third_party\glfw-3.4\CMakeLists.txt",
  "$Root\third_party\stb\stb_image.h"
)) {
  if (-not (Test-Path $p)) { throw "Missing dependency: $p" }
}

$BuildDir = Join-Path $Root "build-mingw"
if ($Clean -and (Test-Path $BuildDir)) {
  Remove-Item -Recurse -Force $BuildDir
}
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$toolchain = Join-Path $Root "cmake\w64devkit-toolchain.cmake"
$cmakeArgs = @(
  "-S", $Root,
  "-B", $BuildDir,
  "-G", "Ninja",
  "-DCMAKE_BUILD_TYPE=$Config",
  "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
  "-DW64DEVKIT_ROOT=$W64Root",
  "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
)
cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $BuildDir --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$exe = Join-Path $BuildDir "tsdf_scan_app.exe"
Write-Host "Build OK."
Write-Host "Run:"
Write-Host "  $exe $Root\configs\live_scan.json"
