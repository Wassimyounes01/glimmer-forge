[CmdletBinding()]
param(
    [ValidateSet('Start','Stop','Status','CheckOnly')][string]$Mode = 'CheckOnly',
    [ValidateSet('q8_turbo','q8_turbo_np6','q8_evo','q8_swarm','nope_q6k_max_131k','nope_q6k_max_160k','nope_hybrid_160k','nope_hybrid_256k','ora_256k','ora_512k')][string]$Profile = 'q8_evo',
    [ValidateRange(1024,65535)][int]$Port = 18448,
    [switch]$AllowProdPort,
    [string]$ModelPath = '',
    [string]$DraftPath = '',
    [string]$MmprojPath = '',
    [string]$ChatTemplatePath = '',
    [string]$LoraPath = '',
    [string]$OverrideTensor = '',
    [ValidateRange(0,524288)][int]$KvPoolSize = 0,
    [ValidateRange(0,524288)][int]$ContextPerSlot = 0,
    [ValidateRange(0,16)][int]$Parallel = 0,
    [ValidateRange(0,16)][int]$Threads = 0,
    [ValidateRange(1,16)][int]$ThreadsBatch = 8,
    [string]$CpuRange = '0-7',
    [ValidateRange(0,1)][int]$CpuStrict = 1,
    [ValidateRange(-1,3)][int]$Prio = 2,
    [ValidateRange(0,100)][int]$Poll = 100,
    [ValidateRange(0,1)][int]$PollBatch = 1,
    [ValidateSet('auto','mmap','none','mlock')][string]$LoadMode = '',
    [switch]$NoOpOffload,
    [ValidateSet('f16','q8_0','q4_0')][string]$CacheTypeK = 'q8_0',
    [ValidateSet('f16','q8_0','q4_0')][string]$CacheTypeV = 'q8_0',
    [ValidateSet('none','draft-dflash','draft-dflash2','draft-dspark')][string]$SpecType = 'draft-dflash',
    [ValidateSet('f16','q8_0','q4_0')][string]$DraftCacheType = 'q8_0',
    [ValidateRange(4,24)][int]$DraftMax = 16,
    [string]$DraftMinP = '',
    [ValidateRange(64,512)][int]$DraftUBatch = 128,
    [ValidateRange(1,16)][int]$DraftThreads = 4,
    [ValidateRange(0,1)][int]$DraftPoll = 1,
    [switch]$NoDraftBackendSampling,
    [ValidateRange(256,4096)][int]$Batch = 1024,
    [ValidateRange(128,2048)][int]$UBatch = 256,
    [ValidateRange(0,4096)][int]$CacheReuse = 256,
    [string]$SlotPromptSimilarity = '0.50',
    [ValidateRange(0,64)][int]$SwaCheckpoints = 8,
    [switch]$SwaFull,
    [ValidateRange(0,32768)][int]$CacheRamMiB = 6144,
    [switch]$OffloadMmproj,
    [switch]$NoDraft,
    [ValidateRange(1024,65536)][int]$MinAvailPhysRamMiB = 4096,
    [ValidateRange(2048,65536)][int]$MinAvailCommitMiB = 6144,
    [ValidateRange(1000,32607)][int]$RequiredFreeVramMiB = 0,
    [switch]$DryRun,
    [switch]$CheckOnly,
    [switch]$SkipLiveGpu,
    [string[]]$BusyProcessGuard = @(),
    [switch]$OutputJson
)

$ErrorActionPreference = 'Stop'

# Guard against touching production port 18438
if ($Port -eq 18438 -and -not $AllowProdPort) {
    throw "Refusing to bind production Glimmer port 18438. Use isolated port 18448 or pass -AllowProdPort."
}

$engineDir = $PSScriptRoot
$labRoot = Split-Path -Parent $engineDir
$pathsFile = Join-Path $labRoot 'paths.json'
if (-not (Test-Path -LiteralPath $pathsFile -PathType Leaf)) {
    $pathsFile = Join-Path $labRoot 'paths.example.json'
}
$paths = Get-Content -LiteralPath $pathsFile -Raw -Encoding UTF8 | ConvertFrom-Json

# Apply Round-3 speed-verified profile defaults unless explicitly overridden on CLI
$profileDefaults = @{
    'q8_turbo'          = @{ KvPool = 98304;  Parallel = 4; Threads = 6; ReqVram = 30400; WeightProfile = 'q8_0';         DefaultBuild = 'Glimmer-1.5-Evo-v1-Q8_0.gguf';        DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'q8_turbo_np6'      = @{ KvPool = 98304;  Parallel = 6; Threads = 6; ReqVram = 30600; WeightProfile = 'q8_0';         DefaultBuild = 'Glimmer-1.5-Evo-v1-Q8_0.gguf';        DraftMinP = '0.30'; LoadMode = 'none'; NoOpOffload = $true }
    'q8_evo'            = @{ KvPool = 98304;  Parallel = 4; Threads = 6; ReqVram = 30400; WeightProfile = 'q8_0';         DefaultBuild = 'Glimmer-1.5-Evo-v1-Q8_0.gguf';        DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'q8_swarm'          = @{ KvPool = 98304;  Parallel = 6; Threads = 4; ReqVram = 30600; WeightProfile = 'q8_0';         DefaultBuild = 'Glimmer-1.5-Evo-v1-Q8_0.gguf';        DraftMinP = '0.30'; LoadMode = 'none'; NoOpOffload = $true }
    'nope_q6k_max_131k' = @{ KvPool = 131072; Parallel = 6; Threads = 6; ReqVram = 27600; WeightProfile = 'nope_q6k_max'; DefaultBuild = 'Glimmer-1.5-Evo-v2-NoPE-Q6K-Max.gguf'; DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'nope_q6k_max_160k' = @{ KvPool = 163840; Parallel = 6; Threads = 6; ReqVram = 27900; WeightProfile = 'nope_q6k_max'; DefaultBuild = 'Glimmer-1.5-Evo-v2-NoPE-Q6K-Max.gguf'; DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'nope_hybrid_160k'  = @{ KvPool = 163840; Parallel = 6; Threads = 6; ReqVram = 22500; WeightProfile = 'nope_hybrid';  DefaultBuild = 'Glimmer-1.5-Evo-v1-NoPE-Hybrid.gguf';  DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'nope_hybrid_256k'  = @{ KvPool = 262144; Parallel = 6; Threads = 6; ReqVram = 23200; WeightProfile = 'nope_hybrid';  DefaultBuild = 'Glimmer-1.5-Evo-v1-NoPE-Hybrid.gguf';  DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'ora_256k'          = @{ KvPool = 262144; Parallel = 6; Threads = 6; ReqVram = 15200; WeightProfile = 'ora_3.1bpw';   DefaultBuild = '';                                    DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
    'ora_512k'          = @{ KvPool = 524288; Parallel = 6; Threads = 6; ReqVram = 17000; WeightProfile = 'ora_3.1bpw';   DefaultBuild = '';                                    DraftMinP = '0.20'; LoadMode = 'mmap'; NoOpOffload = $false }
}
$preset = $profileDefaults[$Profile]

if ($KvPoolSize -le 0) { $KvPoolSize = [int]$preset.KvPool }
if ($ContextPerSlot -le 0) {
    $ContextPerSlot = if ($KvPoolSize -gt 262144) { 262144 } else { $KvPoolSize }
}
if ($Parallel -le 0) { $Parallel = [int]$preset.Parallel }
if ($Threads -le 0) { $Threads = [int]$preset.Threads }
if ([string]::IsNullOrWhiteSpace($DraftMinP)) { $DraftMinP = [string]$preset.DraftMinP }
if ([string]::IsNullOrWhiteSpace($LoadMode)) { $LoadMode = [string]$preset.LoadMode }
$effectiveNoOpOffload = $NoOpOffload -or ([bool]$preset.NoOpOffload)
if ($RequiredFreeVramMiB -le 0) { $RequiredFreeVramMiB = [int]$preset.ReqVram }

if ($KvPoolSize % 256 -ne 0) { throw "KvPoolSize ($KvPoolSize) must be a multiple of 256." }
if ($ContextPerSlot % 256 -ne 0) { throw "ContextPerSlot ($ContextPerSlot) must be a multiple of 256." }
if ($ContextPerSlot -gt $KvPoolSize) { throw "ContextPerSlot ($ContextPerSlot) cannot exceed KvPoolSize ($KvPoolSize)." }
if ($UBatch -gt $Batch) { throw "UBatch ($UBatch) cannot exceed Batch ($Batch)." }

$llamaExe = Join-Path ([string]$paths.llama_bin_dir) 'llama-server.exe'
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $resolvedBuild = ''
    if (-not [string]::IsNullOrWhiteSpace([string]$preset.DefaultBuild)) {
        $cand = Join-Path (Join-Path ([string]$paths.weights_root) 'builds') ([string]$preset.DefaultBuild)
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $resolvedBuild = $cand
        }
    }
    $ModelPath = if ($resolvedBuild) { $resolvedBuild } else { [string]$paths.base_q8_gguf }
}
if ([string]::IsNullOrWhiteSpace($DraftPath)) { $DraftPath = [string]$paths.dflash_gguf }
if ([string]::IsNullOrWhiteSpace($MmprojPath)) { $MmprojPath = [string]$paths.mmproj_gguf }
if ([string]::IsNullOrWhiteSpace($ChatTemplatePath)) { $ChatTemplatePath = [string]$paths.chat_template }

$stateFile = Join-Path $engineDir "evo_server_${Port}.json"

function Get-StrataResourceStatus {
    param([bool]$EnforceLiveGpu)

    $blockers = New-Object System.Collections.Generic.List[string]
    $warnings = New-Object System.Collections.Generic.List[string]

    # 1. STOP / pause.flag check
    $flagCandidates = @(
        (Join-Path $labRoot 'STOP'),
        (Join-Path $labRoot 'pause.flag'),
        (Join-Path $labRoot 'evoloop\STOP'),
        (Join-Path $labRoot 'evoloop\pause.flag')
    )
    foreach ($fp in $flagCandidates) {
        if (Test-Path -LiteralPath $fp) {
            $blockers.Add("STOP/pause flag present: $fp")
        }
    }

    # 2. Configurable GPU-busy process guard
    $allBusy = @()
    if ($BusyProcessGuard.Count -gt 0) { $allBusy += $BusyProcessGuard }
    if ($env:GLIMMERFORGE_BUSY_PROCS) {
        $allBusy += ($env:GLIMMERFORGE_BUSY_PROCS -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    }
    $activeBusyNames = @()
    foreach ($bp in $allBusy) {
        $bn = [IO.Path]::GetFileNameWithoutExtension($bp)
        $found = @(Get-Process -Name $bn -ErrorAction SilentlyContinue)
        if ($found.Count -gt 0) {
            $activeBusyNames += @($found | ForEach-Object { $_.ProcessName })
        }
    }
    if ($activeBusyNames.Count -gt 0) {
        $blockers.Add("Configured GPU-busy process active: $($activeBusyNames -join ', ')")
    }

    # 3. Windows physical RAM & available commit check
    $os = Get-CimInstance Win32_OperatingSystem
    $availPhysMiB = [int]([math]::Floor([double]$os.FreePhysicalMemory / 1024.0))
    $totalPhysMiB = [int]([math]::Floor([double]$os.TotalVisibleMemorySize / 1024.0))
    $availCommitMiB = [int]([math]::Floor([double]$os.FreeVirtualMemory / 1024.0))
    $totalCommitMiB = [int]([math]::Floor([double]$os.TotalVirtualMemorySize / 1024.0))

    if ($availPhysMiB -lt $MinAvailPhysRamMiB) {
        $blockers.Add("Insufficient physical RAM: ${availPhysMiB} MiB < ${MinAvailPhysRamMiB} MiB")
    }
    if ($availCommitMiB -lt $MinAvailCommitMiB) {
        $blockers.Add("Insufficient Windows commit: ${availCommitMiB} MiB < ${MinAvailCommitMiB} MiB")
    }

    # 4. Binary & weight file presence check (strict on live Start; soft warning in CheckOnly/DryRun)
    foreach ($pair in @(
        @('llama-server.exe', $llamaExe),
        @('model GGUF', $ModelPath)
    )) {
        if (-not (Test-Path -LiteralPath $pair[1] -PathType Leaf)) {
            $msg = "Missing $($pair[0]) at $($pair[1])"
            if ($EnforceLiveGpu) { $blockers.Add($msg) } else { $warnings.Add("[dry-run] $msg") }
        }
    }
    if ((-not $NoDraft) -and ($SpecType -ne 'none') -and (-not (Test-Path -LiteralPath $DraftPath -PathType Leaf))) {
        $msg = "Missing DFlash draft GGUF at $DraftPath"
        if ($EnforceLiveGpu) { $blockers.Add($msg) } else { $warnings.Add("[dry-run] $msg") }
    }

    # 5. RTX 5090 read-only nvidia-smi check (skipped when -SkipLiveGpu is set for offline tests)
    $gpuInfo = $null
    if ($SkipLiveGpu -and (-not $EnforceLiveGpu)) {
        $warnings.Add("[dry-run] Live GPU query skipped (-SkipLiveGpu)")
    } else {
        try {
            $smi = & nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits 2>$null
            if ($LASTEXITCODE -eq 0 -and $smi) {
                $first = ($smi | Select-Object -First 1) -split ','
                if ($first.Count -ge 5) {
                    $gpuInfo = [pscustomobject]@{
                        name            = $first[0].Trim()
                        total_mib       = [int][double]$first[1].Trim()
                        free_mib        = [int][double]$first[2].Trim()
                        used_mib        = [int][double]$first[3].Trim()
                        utilization_pct = [int][double]$first[4].Trim()
                    }
                    if ($gpuInfo.free_mib -lt $RequiredFreeVramMiB) {
                        $msg = "RTX 5090 free VRAM ($($gpuInfo.free_mib) MiB) < required ($RequiredFreeVramMiB MiB)"
                        if ($EnforceLiveGpu) { $blockers.Add($msg) } else { $warnings.Add("[dry-run] $msg") }
                    }
                    if ($gpuInfo.utilization_pct -gt 65) {
                        $msg = "GPU utilization busy ($($gpuInfo.utilization_pct)% > 65%)"
                        if ($EnforceLiveGpu) { $blockers.Add($msg) } else { $warnings.Add("[dry-run] $msg") }
                    }
                }
            }
        } catch {
            if ($EnforceLiveGpu) { $blockers.Add("nvidia-smi unavailable") } else { $warnings.Add("nvidia-smi unavailable in dry-run") }
        }
    }

    return [pscustomobject]@{
        passed             = ($blockers.Count -eq 0)
        blockers           = @($blockers)
        warnings           = @($warnings)
        avail_phys_mib     = $availPhysMiB
        total_phys_mib     = $totalPhysMiB
        avail_commit_mib   = $availCommitMiB
        total_commit_mib   = $totalCommitMiB
        active_busy_procs  = $activeBusyNames
        gpu                = $gpuInfo
        stop_flags_checked = $flagCandidates
    }
}

# Build verified llama-server b13468 argv
$argsList = New-Object System.Collections.Generic.List[string]
foreach ($item in @(
    '-m', $ModelPath,
    '-a', 'glimmer-evo',
    '--host', '127.0.0.1',
    '--port', "$Port",
    '--offline', '--no-ui', '--cors-origins', 'localhost', '--no-cors-credentials',
    '--metrics', '--slots',
    '--jinja', '--chat-template-file', $ChatTemplatePath,
    '--reasoning-effort', 'low', '--reasoning-format', 'deepseek',
    '--temp', '1.00', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.00',
    '-c', "$KvPoolSize", '-np', "$Parallel", '-ngl', '99',
    '--fit', 'off', '--flash-attn', 'on',
    '--cache-type-k', $CacheTypeK, '--cache-type-v', $CacheTypeV,
    '--load-mode', $LoadMode,
    '-b', "$Batch", '-ub', "$UBatch",
    '-t', "$Threads", '-tb', "$ThreadsBatch",
    '--cpu-range', $CpuRange, '--cpu-strict', "$CpuStrict",
    '--cpu-range-batch', $CpuRange, '--cpu-strict-batch', "$CpuStrict",
    '--prio', "$Prio", '--prio-batch', "$Prio", '--poll', "$Poll", '--poll-batch', "$PollBatch",
    '--cache-reuse', "$CacheReuse",
    '--slot-prompt-similarity', $SlotPromptSimilarity,
    '--swa-checkpoints', "$SwaCheckpoints",
    '--cache-ram', "$CacheRamMiB", '--cache-idle-slots',
    '--sleep-idle-seconds', '1800', '--no-warmup',
    '--log-colors', 'off', '--log-timestamps'
)) { $argsList.Add($item) }

if ($effectiveNoOpOffload) {
    $argsList.Add('--no-op-offload')
}
if ($Parallel -gt 1) {
    $argsList.Add('--kv-unified')
}
if ($KvPoolSize -gt $ContextPerSlot -and $Parallel -gt 1) {
    $argsList.Add('--kv-unified-per-slot')
    $argsList.Add("$ContextPerSlot")
}
if ($SwaFull) {
    $argsList.Add('--swa-full')
}
if (-not [string]::IsNullOrWhiteSpace($MmprojPath)) {
    $argsList.Add('--mmproj')
    $argsList.Add($MmprojPath)
    if (-not $OffloadMmproj) {
        $argsList.Add('--no-mmproj-offload')
    }
}
if ((-not $NoDraft) -and ($SpecType -ne 'none') -and (-not [string]::IsNullOrWhiteSpace($DraftPath))) {
    foreach ($dItem in @(
        '-md', $DraftPath,
        '--spec-type', $SpecType,
        '--spec-draft-type-k', $DraftCacheType,
        '--spec-draft-type-v', $DraftCacheType,
        '--spec-draft-n-max', "$DraftMax",
        '--spec-draft-p-min', $DraftMinP,
        '--spec-draft-n-ubatch', "$DraftUBatch",
        '-ngld', '99',
        '--spec-draft-threads', "$DraftThreads",
        '--spec-draft-cpu-range', $CpuRange,
        '--spec-draft-cpu-strict', "$CpuStrict",
        '--spec-draft-cpu-strict-batch', "$CpuStrict",
        '--spec-draft-prio', "$Prio",
        '--spec-draft-prio-batch', "$Prio",
        '--spec-draft-poll', "$DraftPoll",
        '--spec-draft-poll-batch', "$DraftPoll"
    )) { $argsList.Add($dItem) }
    if (-not $NoDraftBackendSampling) {
        $argsList.Add('--spec-draft-backend-sampling')
    }
}
if (-not [string]::IsNullOrWhiteSpace($LoraPath)) {
    $argsList.Add('--lora')
    $argsList.Add($LoraPath)
}
if (-not [string]::IsNullOrWhiteSpace($OverrideTensor)) {
    $argsList.Add('--override-tensor')
    $argsList.Add($OverrideTensor)
}

if ($Mode -eq 'Stop') {
    if (-not (Test-Path -LiteralPath $stateFile -PathType Leaf)) {
        Write-Output "No managed evo server state on port $Port."
        return
    }
    $st = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    $p = Get-Process -Id ([int]$st.pid) -ErrorAction SilentlyContinue
    if ($p) {
        Stop-Process -InputObject $p -Force
        $null = $p.WaitForExit(10000)
    }
    Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
    Write-Output "Stopped evo server (PID $($st.pid), port $Port)."
    return
}

if ($Mode -eq 'Status') {
    if (-not (Test-Path -LiteralPath $stateFile -PathType Leaf)) {
        Write-Output "Evo server on port $Port is stopped."
        return
    }
    Get-Content -LiteralPath $stateFile -Raw
    return
}

$isDry = $DryRun -or $CheckOnly -or ($Mode -eq 'CheckOnly')
$guard = Get-StrataResourceStatus -EnforceLiveGpu (-not $isDry)

if ($isDry) {
    $payload = [pscustomobject]@{
        mode           = 'dry_run'
        profile        = $Profile
        weight_profile = $preset.WeightProfile
        port           = $Port
        exe            = $llamaExe
        ccd0_pinning   = [pscustomobject]@{
            cpu_range     = $CpuRange
            cpu_strict    = $CpuStrict
            threads       = $Threads
            threads_batch = $ThreadsBatch
            prio          = $Prio
        }
        kv_pool_size   = $KvPoolSize
        args           = @($argsList)
        guard          = $guard
    }
    if ($OutputJson) {
        $payload | ConvertTo-Json -Depth 6
    } else {
        Write-Output "Profile: $Profile | Port: $Port | KV Pool: $KvPoolSize | CCD0: $CpuRange (strict=$CpuStrict, t=$Threads, tb=$ThreadsBatch, prio=$Prio)"
        Write-Output "Guard Passed: $($guard.passed) | Blockers: $($guard.blockers -join '; ')"
        Write-Output "Exe: $llamaExe"
        Write-Output "Args: $($argsList -join ' ')"
    }
    return
}

# Mode -eq 'Start'
if (-not $guard.passed) {
    throw "Strata pre-launch resource guard blocked start: $($guard.blockers -join '; ')"
}
$activePorts = @([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() | Where-Object { $_.Port -eq $Port })
if ($activePorts.Count -gt 0) {
    throw "Port $Port is already occupied."
}

$logsDir = Join-Path $engineDir 'logs'
if (-not (Test-Path -LiteralPath $logsDir -PathType Container)) {
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$outLog = Join-Path $logsDir "evo-${Port}-${stamp}.out.log"
$errLog = Join-Path $logsDir "evo-${Port}-${stamp}.err.log"

$proc = Start-Process -FilePath $llamaExe -ArgumentList @($argsList) -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $outLog -RedirectStandardError $errLog

$record = [pscustomobject]@{
    pid          = $proc.Id
    port         = $Port
    profile      = $Profile
    kv_pool_size = $KvPoolSize
    model_path   = $ModelPath
    out_log      = $outLog
    err_log      = $errLog
    started_utc  = [DateTime]::UtcNow.ToString('o')
}
$record | ConvertTo-Json | Set-Content -LiteralPath $stateFile -Encoding UTF8
Write-Output "Started Glimmer evo server PID=$($proc.Id) on http://127.0.0.1:${Port}/v1 (profile=$Profile)"
