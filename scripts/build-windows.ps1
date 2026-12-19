<#
.SYNOPSIS
    Build Hawk-LLM on Windows 11 optimized specifically for AMD Ryzen 7 H 255 (Zen 4 AVX-512)
    + AMD Radeon 780M (RDNA 3 / gfx1103).

.DESCRIPTION
    Compiles the native Rust engine with full Zen 4 SIMD instructions (AVX-512F/VNNI/BF16/FMA),
    LTO=fat, and embedded pure-Rust SPIR-V Vulkan RDNA 3 shader compilation (no Vulkan SDK needed!).
#>

param(
    [switch]$NativeCpu = $true,
    [switch]$RunTests = $true
)

$ErrorActionPreference = "Stop"

Write-Host "=== Building Hawk-LLM for AMD Ryzen 7 H 255 (Zen 4) + Radeon 780M (RDNA 3) ===" -ForegroundColor Cyan

if ($NativeCpu) {
    $env:RUSTFLAGS = "-C target-cpu=znver4 -C target-feature=+avx512f,+avx512bw,+avx512vl,+avx512dq,+avx512vnni,+avx512bf16,+fma"
    Write-Host "RUSTFLAGS = $env:RUSTFLAGS" -ForegroundColor Yellow
} else {
    $env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
}

if ($RunTests) {
    Write-Host "`n[1/2] Running workspace unit & synthetic Qwen4 tests..." -ForegroundColor Green
    cargo test --workspace --release
}

Write-Host "`n[2/2] Compiling release binary target\release\hawk-llm.exe..." -ForegroundColor Green
cargo build --release --bin hawk-llm

Write-Host "`nBuild succeeded! Binary ready at: target\release\hawk-llm.exe" -ForegroundColor Cyan
Write-Host "Quick self-benchmark: .\target\release\hawk-llm.exe bench" -ForegroundColor White
