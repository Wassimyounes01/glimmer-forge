<#
.SYNOPSIS
    GlimmerForge EvoLoop v2 launcher (Windows PowerShell 5.1 compatible).
    Starts, monitors, or cleanly halts the Instant Wake-Up Evolutionary Loop.
#>
param(
    [ValidateSet("Simulate", "Live")]
    [string]$Mode = "Simulate",

    [string]$StateDir = "",

    [ValidateSet("EventSupervisor", "SelfChain", "SingleGen")]
    [string]$ChainMode = "EventSupervisor",

    [int]$MaxGenerations = 0,
    [int]$Port = 18448,
    [double]$TargetPrimary = 0.90,
    [double]$TargetHoldout = 0.8333,
    [double]$TargetVppm = 20.0,
    [double]$TargetVramSavedMib = 3500.0,
    [double]$MaxPerplexity = 0.0,
    [double]$MaxPplRegressionPct = 0.0,
    [string]$SimProfile = "standard",
    [string]$PythonExe = "",
    [string[]]$BusyProcessGuard = @(),

    [switch]$Stop,
    [switch]$ClearStop,
    [switch]$Status
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$EvoLoopPy = Join-Path $PSScriptRoot "evo_loop.py"

if (-not $StateDir) {
    $StateDir = Join-Path $PSScriptRoot "state"
}

if (-not (Test-Path -LiteralPath $EvoLoopPy)) {
    Write-Error "Missing evo_loop.py at $EvoLoopPy"
    exit 2
}

if (-not $PythonExe) {
    if ($env:GLIMMERFORGE_PYTHON -and (Test-Path -LiteralPath $env:GLIMMERFORGE_PYTHON)) {
        $PythonExe = $env:GLIMMERFORGE_PYTHON
    } else {
        $PythonCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($PythonCmd) {
            $PythonExe = $PythonCmd.Source
        }
    }
}
if (-not $PythonExe) {
    Write-Error "No Python interpreter found. Pass -PythonExe or set GLIMMERFORGE_PYTHON."
    exit 2
}

if (-not (Test-Path -LiteralPath $StateDir)) {
    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
}

$StopFile = Join-Path $StateDir "STOP"
$PauseFile = Join-Path $StateDir "pause.flag"
$RootStopFile = Join-Path $RepoRoot "STOP"
$RootPauseFile = Join-Path $RepoRoot "pause.flag"

if ($Stop) {
    $Stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    Set-Content -LiteralPath $StopFile -Value "STOP requested at $Stamp" -Encoding Ascii
    Write-Output "STOP sentinel written: $StopFile"
    exit 0
}

if ($ClearStop) {
    if (Test-Path -LiteralPath $StopFile) { Remove-Item -LiteralPath $StopFile -Force }
    if (Test-Path -LiteralPath $PauseFile) { Remove-Item -LiteralPath $PauseFile -Force }
    Write-Output "Cleared state-dir STOP/pause flags in $StateDir"
}

if ($Status) {
    & $PythonExe -I -B $EvoLoopPy --state-dir $StateDir --status
    exit $LASTEXITCODE
}

# Pre-flight safety guards (zero polling sleep)
if ((Test-Path -LiteralPath $StopFile) -or (Test-Path -LiteralPath $RootStopFile)) {
    Write-Warning "HALTED: STOP file is active. Pass -ClearStop or remove STOP before launching."
    exit 3
}
if ((Test-Path -LiteralPath $PauseFile) -or (Test-Path -LiteralPath $RootPauseFile)) {
    Write-Warning "HALTED: pause.flag is active in repo/state directory."
    exit 3
}

# Generic configurable GPU-busy process guard
$AllBusy = @()
if ($BusyProcessGuard.Count -gt 0) {
    $AllBusy += $BusyProcessGuard
}
if ($env:GLIMMERFORGE_BUSY_PROCS) {
    $AllBusy += ($env:GLIMMERFORGE_BUSY_PROCS -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
}
foreach ($ProcName in $AllBusy) {
    $BaseName = [IO.Path]::GetFileNameWithoutExtension($ProcName)
    $Running = Get-Process -Name $BaseName -ErrorAction SilentlyContinue
    if ($Running) {
        Write-Warning "HALTED: Configured GPU-busy process '$ProcName' detected."
        exit 3
    }
}

# Host RAM, Commit & GPU VRAM guards (enforced in Live mode)
if ($Mode -eq "Live") {
    $OsInfo = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($OsInfo) {
        $AvailRamMiB = [math]::Floor($OsInfo.FreePhysicalMemory / 1024)
        $AvailCommitMiB = [math]::Floor($OsInfo.FreeVirtualMemory / 1024)
        if ($AvailRamMiB -lt 4096) {
            Write-Warning "HALTED: Free physical RAM ($AvailRamMiB MiB) < 4096 MiB safety floor."
            exit 3
        }
        if ($AvailCommitMiB -lt 4096) {
            Write-Warning "HALTED: Free system commit ($AvailCommitMiB MiB) < 4096 MiB safety floor."
            exit 3
        }
    }
    $NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($NvidiaSmi) {
        $VramLine = & $NvidiaSmi.Source --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        if ($VramLine) {
            $FreeVramMiB = [int]$VramLine.Trim()
            if ($FreeVramMiB -lt 2048) {
                Write-Warning "HALTED: Free GPU VRAM ($FreeVramMiB MiB) < 2048 MiB floor."
                exit 3
            }
        }
    }
}

$PyArgs = @(
    "-I", "-B", $EvoLoopPy,
    "--state-dir", $StateDir,
    "--lab-root", $RepoRoot,
    "--mode", $Mode.ToLowerInvariant(),
    "--sim-profile", $SimProfile,
    "--max-generations", "$MaxGenerations",
    "--port", "$Port",
    "--target-primary", "$TargetPrimary",
    "--target-holdout", "$TargetHoldout",
    "--target-vppm", "$TargetVppm",
    "--target-vram-saved", "$TargetVramSavedMib"
)

if ($AllBusy.Count -gt 0) {
    $PyArgs += "--gpu-busy-processes"
    $PyArgs += ($AllBusy -join ",")
}
if ($MaxPerplexity -gt 0.0) {
    $PyArgs += "--max-perplexity"
    $PyArgs += "$MaxPerplexity"
}
if ($MaxPplRegressionPct -gt 0.0) {
    $PyArgs += "--max-ppl-regression-pct"
    $PyArgs += "$MaxPplRegressionPct"
}
if ($ChainMode -eq "SingleGen") {
    $PyArgs += "--step-worker"
} elseif ($ChainMode -eq "SelfChain") {
    $PyArgs += "--step-worker"
    $PyArgs += "--self-chain"
}

& $PythonExe @PyArgs
exit $LASTEXITCODE
