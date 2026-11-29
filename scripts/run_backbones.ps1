$ErrorActionPreference = "Continue"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$runs = @(
    @{ name = "i4_xlmr_base_s42"; cfg = "configs/eng/i4_xlmr_base.yaml"; encoder = "models/xlm-roberta-base" },
    @{ name = "i6_neobert_s42"; cfg = "configs/eng/i6_neobert.yaml"; encoder = "models/NeoBERT" },
    @{ name = "i5_xlmr_large_s42"; cfg = "configs/eng/i5_xlmr_large.yaml"; encoder = "models/xlm-roberta-large" }
)

foreach ($run in $runs) {
    $dir = "artifacts/eng/runs/$($run.name)"
    if (Test-Path "$dir/summary.json") {
        Write-Host "skip $($run.name) (already done)"
        continue
    }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Host "=== $($run.name) ==="
    $started = Get-Date
    .\.venv\Scripts\python.exe -m src.eng.cli train --config $run.cfg --name $run.name --seed 42 --eval-dev-test --override encoder.name=$($run.encoder) *> "$dir\train.log"
    $code = $LASTEXITCODE
    $elapsed = (Get-Date) - $started
    if (Test-Path "$dir/summary.json") {
        Write-Host ("done {0} in {1:F1} min" -f $run.name, $elapsed.TotalMinutes)
    }
    else {
        Write-Host "FAIL $($run.name) exit $code"
        Get-Content "$dir\train.log" -Tail 20
    }
}
Write-Host "BACKBONES DONE"
