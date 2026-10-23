<#
.SYNOPSIS
    Set Athena up on this computer with one command.

.DESCRIPTION
    Run from the repository folder in PowerShell:

        powershell -ExecutionPolicy Bypass -File .\setup.ps1

    It checks Python and Ollama, creates .venv and installs the Python
    packages, creates .env from .env.example if there is none, pulls the
    models every mode needs, and checks the GPU. Anything already done
    is skipped, so it is safe to run again.

    Nothing is installed without asking: if Ollama is missing it offers
    to install it with winget, and Ultra's large downloads are only
    described (see README).

.PARAMETER Minimal
    Pull only Balanced's model (gemma3:12b), about 8 GB, instead of all.

.PARAMETER Ultra
    Also pull Ultra's gatherer model (gpt-oss:20b, about 13 GB).

.PARAMETER Benchmark
    Run the mode benchmark at the end to tune the limits for this machine.

.PARAMETER DryRun
    Say what would be done, change nothing.
#>

param(
    [switch]$Minimal,
    [switch]$Ultra,
    [switch]$Benchmark,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Ok($text) { Write-Host "   OK   $text" -ForegroundColor Green }
function Todo($text) { Write-Host "   ...  $text" -ForegroundColor Yellow }
function Fail($text) { Write-Host "   !!   $text" -ForegroundColor Red }

function Run($description, [scriptblock]$action) {
    if ($DryRun) { Todo "would $description"; return }
    Todo $description
    & $action
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "Failed: $description (exit $LASTEXITCODE)" }
}

# ------------------------------------------------------------------
Step "Python"
$python = $null
foreach ($version in @("3.15", "3.14", "3.13", "3.12", "3.11")) {
    try {
        $found = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { $python = @("py", "-$version"); Ok "Python $version"; break }
    } catch { }
}
if (-not $python) {
    Fail "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ and run this again."
    exit 1
}

# ------------------------------------------------------------------
Step "Python packages"
if (Test-Path ".venv\Scripts\python.exe") {
    Ok ".venv already exists"
} else {
    Run "create .venv" { & $python[0] $python[1] -m venv .venv }
}
Run "install requirements.txt" {
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
    & .\.venv\Scripts\python.exe -m pip install -r requirements.txt --quiet
}

# ------------------------------------------------------------------
Step "Settings"
if (Test-Path ".env") {
    Ok ".env already exists (left as it is)"
} else {
    Run "create .env from .env.example" { Copy-Item .env.example .env }
}

# ------------------------------------------------------------------
Step "Ollama"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Fail "Ollama is not installed."
    if ($DryRun) {
        Todo "would offer to install it with: winget install Ollama.Ollama"
    } else {
        $answer = Read-Host "   Install Ollama now with winget? [y/N]"
        if ($answer -match '^(y|yes)$') {
            Run "install Ollama" { winget install --id Ollama.Ollama -e --accept-source-agreements }
            $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
        } else {
            Fail "Install Ollama from https://ollama.com/download and run this again."
            exit 1
        }
    }
} else {
    Ok "Ollama installed"
}

if (-not $DryRun) {
    $up = $false
    try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/version -TimeoutSec 3 | Out-Null; $up = $true } catch { }
    if (-not $up) {
        $app = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
        if (Test-Path $app) { Start-Process $app } else { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden }
        for ($i = 0; $i -lt 20 -and -not $up; $i++) {
            Start-Sleep 1
            try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/version -TimeoutSec 2 | Out-Null; $up = $true } catch { }
        }
    }
    if ($up) { Ok "Ollama is running" } else { Fail "Ollama did not start; open the Ollama app and run this again."; exit 1 }
}

# ------------------------------------------------------------------
Step "Models"
$models = if ($Minimal) { @("gemma3:12b") } else { @("gemma3:12b", "qwen3:8b", "gemma3:4b", "nomic-embed-text") }
if ($Ultra) { $models += "gpt-oss:20b" }

$installed = @()
try {
    $installed = (& ollama list 2>$null) | Select-Object -Skip 1 | ForEach-Object { ($_ -split "\s+")[0] }
} catch { }
foreach ($model in $models) {
    if ($installed -contains $model -or $installed -contains "${model}:latest") {
        Ok "$model already pulled"
    } else {
        Run "pull $model" { & ollama pull $model }
    }
}

# ------------------------------------------------------------------
Step "GPU"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) | Select-Object -First 1
    Ok "NVIDIA GPU: $gpu"
} else {
    Todo "No NVIDIA GPU found; Athena will run, more slowly, on the CPU or another GPU Ollama supports."
}

# ------------------------------------------------------------------
if ($Ultra) {
    Step "Ultra (manual)"
    Todo "Ultra also needs llama.cpp's llama-server and the Qwen3-235B-A22B Q4_K_M model (about 142 GB)."
    Todo "Download them yourself, then set ATHENA_ULTRA_SERVER_EXE and ATHENA_ULTRA_MODEL_PATH in .env (see README, Ultra)."
}

# ------------------------------------------------------------------
if ($Benchmark) {
    Step "Benchmark"
    # The benchmark drives the running app (its Limits panel), so it is
    # started there rather than from here.
    Todo "Start Athena, open Limits and press Run benchmark (about 15 minutes) to tune it for this machine."
}

# ------------------------------------------------------------------
Step "Done"
if ($DryRun) {
    Ok "Dry run: nothing was changed."
} else {
    Ok "Start Athena with:  .\.venv\Scripts\python.exe main.py"
}
