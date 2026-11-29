param(
    [string]$Prefix = "final_modernbert_best",
    [string]$Seeds = "42,43,44,45,46",
    [string]$Threshold = "0.51"
)

$ErrorActionPreference = "Continue"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$seedList = $Seeds.Split(",") | ForEach-Object { $_.Trim() }
$runs = @()
foreach ($seed in $seedList) {
    $name = "${Prefix}_s${seed}"
    $dir = "artifacts/eng/runs/$name"
    if (-not (Test-Path "$dir\summary.json")) {
        Write-Host "skip $name (no summary)"
        continue
    }
    if (-not (Test-Path "$dir\test_probs.npy")) {
        Write-Host "=== test inference $name ==="
        .\.venv\Scripts\python.exe -m src.eng.cli eval --run $dir --split test --allow-test *> "$dir\eval_test.log"
        if (-not (Test-Path "$dir\test_probs.npy")) {
            Write-Host "FAIL test inference $name"
            Get-Content "$dir\eval_test.log" -Tail 15
            continue
        }
    }
    $runs += $dir
}

if ($runs.Count -eq 0) {
    Write-Host "No test predictions available."
    exit 1
}

$output = "artifacts/eng/final/${Prefix}_test"
.\.venv\Scripts\python.exe scripts\ensemble.py --runs @runs --split test --threshold $Threshold --output $output
Write-Host "TEST ENSEMBLE DONE: $output"
