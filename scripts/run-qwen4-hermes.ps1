<#
.SYNOPSIS
    Launch Hawk-LLM serving Qwen4-35B-A3B (qwen4exp) tuned for 64 GB RAM / 16 GB VRAM
    and ready for Hermes Agent.

.EXAMPLE
    .\scripts\run-qwen4-hermes.ps1 -ModelPath "D:\Models\Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf"
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,

    [string]$PlePath = "",
    [string]$ModelId = "qwen4-35b-a3b",
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8080,
    [int]$ContextLength = 32768,
    [double]$VramGiB = 16.0,
    [double]$RamGiB = 64.0,
    [int]$Threads = 8
)

$ErrorActionPreference = "Stop"
$Exe = Join-Path (Get-Location) "target\release\hawk-llm.exe"

if (-not (Test-Path $Exe)) {
    Write-Error "hawk-llm.exe not found at $Exe. Run .\scripts\build-windows.ps1 first."
    exit 1
}

$ArgsList = @(
    "serve",
    "--model", $ModelPath,
    "--model-id", $ModelId,
    "--host", $BindHost,
    "--port", "$Port",
    "--ctx", "$ContextLength",
    "--vram-gib", "$VramGiB",
    "--ram-gib", "$RamGiB",
    "--threads", "$Threads",
    "--backend", "hybrid"
)

if ($PlePath -ne "") {
    $ArgsList += @("--ple", $PlePath)
}

Write-Host "Starting Hawk-LLM for Hermes Agent on http://${BindHost}:${Port}/v1 ..." -ForegroundColor Cyan
& $Exe @ArgsList
