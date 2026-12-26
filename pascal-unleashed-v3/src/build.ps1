param(
    [string]$Python = 'python',
    [string]$Zig = 'zig',
    [string]$Cuda12Directory = $env:PASCAL_CUDA_DLLS
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
$env:PYTHONUTF8='1'
if ($Cuda12Directory) { $env:PASCAL_CUDA_DLLS = (Resolve-Path -LiteralPath $Cuda12Directory).Path }
Get-Command $Python,$Zig -ErrorAction Stop | Out-Null

& $Python build_kernels.py build/bin
if ($LASTEXITCODE) { throw 'CUDA kernel compilation failed.' }
& $Zig cc -target x86_64-windows-gnu -O3 -std=c11 -shared -Iinclude -Ibuild/bin native/pascal_unleashed.c -o build/bin/PascalUnleashed.dll '-Wl,--strip-all' '-Wl,--out-implib,build/bin/PascalUnleashed.lib'
if ($LASTEXITCODE) { throw 'Native DLL compilation failed.' }
& $Zig cc -target x86_64-windows-gnu -O2 -Iinclude tools/sdk_example.c build/bin/PascalUnleashed.lib -o build/bin/PascalSdkExample.exe '-Wl,--strip-all'
if ($LASTEXITCODE) { throw 'Native SDK example compilation failed.' }
& $Zig cc -target x86_64-windows-gnu -x c++ -std=c++17 -fno-exceptions -O2 -Iinclude -c tools/sdk_cpp_example.cpp -o build/bin/sdk_cpp_example.o
if ($LASTEXITCODE) { throw 'C++ SDK example compilation failed.' }
& $Zig cc -target x86_64-windows-gnu build/bin/sdk_cpp_example.o build/bin/PascalUnleashed.lib -o build/bin/PascalSdkCppExample.exe '-Wl,--strip-all'
if ($LASTEXITCODE) { throw 'C++ SDK example linking failed.' }
} finally {
    Pop-Location
}
