$ErrorActionPreference = "Continue"

$root = Join-Path (Split-Path -Parent $PSScriptRoot) "models"
$repos = @(
    @{
        name  = "mdeberta-v3-base"
        repo  = "microsoft/mdeberta-v3-base"
        files = @("config.json", "pytorch_model.bin", "spm.model", "tokenizer_config.json")
    },
    @{
        name  = "xlm-roberta-base"
        repo  = "FacebookAI/xlm-roberta-base"
        files = @("config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json")
    },
    @{
        name  = "NeoBERT"
        repo  = "chandar-lab/NeoBERT"
        files = @("config.json", "model.safetensors", "model.py", "rotary.py", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
    },
    @{
        name  = "xlm-roberta-large"
        repo  = "FacebookAI/xlm-roberta-large"
        files = @("config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json")
    }
)

foreach ($entry in $repos) {
    $dir = Join-Path $root $entry.name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($file in $entry.files) {
        $out = Join-Path $dir $file
        if (Test-Path $out) {
            $size = (Get-Item $out).Length
            if ($size -gt 0) {
                Write-Host "skip $($entry.name)/$file ($size bytes)"
                continue
            }
        }
        $part = "$out.part"
        $url = "https://huggingface.co/$($entry.repo)/resolve/main/$file"
        Write-Host "get $($entry.name)/$file"
        curl.exe -L --fail --retry 10 --retry-delay 5 --retry-all-errors --connect-timeout 30 --speed-time 60 --speed-limit 1024 -C - -o $part $url
        if ($LASTEXITCODE -eq 0) {
            Move-Item -Force $part $out
            $size = (Get-Item $out).Length
            Write-Host "ok $($entry.name)/$file ($size bytes)"
        }
        else {
            Write-Host "FAIL $($entry.name)/$file exit $LASTEXITCODE"
        }
    }
}
Write-Host "DONE"
