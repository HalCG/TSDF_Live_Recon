# Prepend w64devkit to PATH for the current PowerShell session.
$W64 = "C:\Users\lee\Downloads\w64devkit"
if (-not (Test-Path "$W64\bin\g++.exe")) {
  throw "w64devkit not found at $W64"
}
$env:PATH = "$W64\bin;" + $env:PATH
$env:W64DEVKIT_HOME = $W64
$env:CC = "$W64\bin\gcc.exe"
$env:CXX = "$W64\bin\g++.exe"
Write-Host "w64devkit ready: $(g++ --version | Select-Object -First 1)"
Write-Host "cmake: $(cmake --version | Select-Object -First 1)"
