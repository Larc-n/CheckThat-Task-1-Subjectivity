$ErrorActionPreference = "Continue"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$runs = @(
    @{ name = "a_ce_nosent"; cfg = "configs/eng/ablation/a_ce_nosent.yaml" },
    @{ name = "b_weighted_ce_nosent"; cfg = "configs/eng/ablation/b_weighted_ce_nosent.yaml" },
    @{ name = "c_focal_nosent"; cfg = "configs/eng/ablation/c_focal_nosent.yaml" },
    @{ name = "e_sent1_concat"; cfg = "configs/eng/ablation/e_sent1_concat.yaml" },
    @{ name = "f_sent3_concat"; cfg = "configs/eng/ablation/f_sent3_concat.yaml" },
    @{ name = "h_meanpool"; cfg = "configs/eng/ablation/h_meanpool.yaml" },
    @{ name = "i_headtail"; cfg = "configs/eng/ablation/i_headtail.yaml" },
    @{ name = "j_weighted_ce_sent3_gated"; cfg = "configs/eng/ablation/j_weighted_ce_sent3_gated.yaml" },
    @{ name = "k_ckptavg_sent3_concat"; cfg = "configs/eng/ablation/k_ckptavg_sent3_concat.yaml" }
)

foreach ($run in $runs) {
    $runName = "$($run.name)_s42"
    $dir = "artifacts/eng/runs/$runName"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Host "=== $runName ==="
    $started = Get-Date
    .\.venv\Scripts\python.exe -m src.eng.cli train --config $run.cfg --name $runName --seed 42 --eval-dev-test *> "$dir\train.log"
    $code = $LASTEXITCODE
    $elapsed = (Get-Date) - $started
    if (Test-Path "$dir\summary.json") {
        Write-Host ("done {0} in {1:F1} min" -f $runName, $elapsed.TotalMinutes)
    }
    else {
        Write-Host "FAIL $runName exit $code"
        Get-Content "$dir\train.log" -Tail 15
    }
}
Write-Host "ALL DONE"
