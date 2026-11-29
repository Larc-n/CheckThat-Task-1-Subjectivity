param(
    [string]$Config = "configs/eng/base.yaml",
    [string]$Prefix = "final_modernbert",
    [string]$Seeds = "42,43,44,45,46",
    [int]$Epochs = 4,
    [string]$CvRun = "",
    [string]$Encoder = ""
)

$ErrorActionPreference = "Continue"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$seedList = $Seeds.Split(",") | ForEach-Object { [int]$_.Trim() }
foreach ($seed in $seedList) {
    $name = "${Prefix}_s${seed}"
    $dir = "artifacts/eng/runs/$name"
    if (Test-Path "$dir/summary.json") {
        Write-Host "skip $name (already done)"
        continue
    }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $cliArgs = @(
        "-m", "src.eng.cli", "final",
        "--config", $Config,
        "--name", $name,
        "--seed", "$seed",
        "--epochs", "$Epochs",
        "--save-model"
    )
    if ($CvRun -ne "") { $cliArgs += @("--cv-run", $CvRun) }
    if ($Encoder -ne "") { $cliArgs += @("--override", "encoder.name=$Encoder") }
    Write-Host "=== $name ==="
    $started = Get-Date
    .\.venv\Scripts\python.exe @cliArgs *> "$dir\train.log"
    $code = $LASTEXITCODE
    $elapsed = (Get-Date) - $started
    if (Test-Path "$dir/summary.json") {
        Write-Host ("done {0} in {1:F1} min" -f $name, $elapsed.TotalMinutes)
    }
    else {
        Write-Host "FAIL $name exit $code"
        Get-Content "$dir\train.log" -Tail 20
    }
}
Write-Host "FINAL SEEDS DONE"
