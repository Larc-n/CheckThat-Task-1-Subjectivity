param(
    [string]$Prefix = "final_modernbert_best",
    [string]$Config = "configs/eng/ablation/g2_sent3_gated_bg2.yaml",
    [string]$Seeds = "42,43,44,45,46",
    [int]$Epochs = 3,
    [string]$CvRun = "artifacts/eng/runs/cv_modernbert_best_s42",
    [string]$Threshold = "0.51",
    [string]$Encoder = ""
)

$ErrorActionPreference = "Continue"

$seedList = $Seeds.Split(",") | ForEach-Object { $_.Trim() }

$runnerArgs = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\run_final_seeds.ps1",
    "-Config", $Config, "-Prefix", $Prefix, "-Seeds", $Seeds, "-Epochs", "$Epochs", "-CvRun", $CvRun
)
if ($Encoder -ne "") { $runnerArgs += @("-Encoder", $Encoder) }
& powershell @runnerArgs

$runs = $seedList | ForEach-Object { "artifacts/eng/runs/${Prefix}_s$_" }
$existing = $runs | Where-Object { Test-Path "$_\summary.json" }
if ($existing.Count -eq 0) {
    Write-Host "No completed final runs; aborting ensemble."
    exit 1
}

$output = "artifacts/eng/final/${Prefix}_dev_test"
.\.venv\Scripts\python.exe scripts\ensemble.py --runs @existing --split dev_test --threshold $Threshold --output $output
Write-Host "DEV-TEST ENSEMBLE DONE: $output"
