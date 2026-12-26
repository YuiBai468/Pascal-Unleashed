param(
    [Parameter(Mandatory=$true)][string]$ComfyRoot,
    [string]$PythonExe,
    [int]$Port = 8197
)
$ErrorActionPreference='Stop'
$ComfyRoot=(Resolve-Path -LiteralPath $ComfyRoot).Path
if (!$PythonExe) { $PythonExe=Join-Path $ComfyRoot '.venv\Scripts\python.exe' }
$python=(Resolve-Path -LiteralPath $PythonExe).Path
$config=Join-Path $PSScriptRoot 'comfy-paths.yaml'
if (!(Test-Path -LiteralPath $python)) { throw 'ComfyUI venv not found' }
Push-Location -LiteralPath $ComfyRoot
try {
    & $python -B main.py --listen 127.0.0.1 --port $Port --force-fp32 --use-pytorch-cross-attention --extra-model-paths-config $config
    if ($LASTEXITCODE) { throw "ComfyUI exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
