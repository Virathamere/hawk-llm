<#
.SYNOPSIS
    Optional: Compile the AMD Radeon 780M (gfx1103) RDNA 3 Wave32 WMMA HIP prefill accelerator DLL.

.DESCRIPTION
    Requires AMD ROCm HIP SDK for Windows (hipcc in PATH).
    If you do not install ROCm, Hawk-LLM automatically runs via Vulkan RDNA 3 + Zen 4 AVX-512!
#>

$ErrorActionPreference = "Stop"

if (-not (Get-Command hipcc -ErrorAction SilentlyContinue)) {
    Write-Error "hipcc not found in PATH. Install AMD ROCm HIP SDK for Windows, or skip this step to use Vulkan RDNA 3."
    exit 1
}

$OutDll = Join-Path (Get-Location) "target\release\hawk_rocm_gfx1103.dll"
New-Item -ItemType Directory -Force -Path (Split-Path $OutDll) | Out-Null

Write-Host "Compiling RDNA 3 (gfx1103) WMMA prefill kernel -> $OutDll" -ForegroundColor Cyan
& hipcc -O3 --offload-arch=gfx1103 -shared -o $OutDll "kernels\hip\qwen4_wmma_gfx1103.hip"

Write-Host "Done! Place hawk_rocm_gfx1103.dll next to hawk-llm.exe for automatic ROCm prefill acceleration." -ForegroundColor Green
