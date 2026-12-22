# Sizinti deneyini izler (yalnizca okur). Cikis: Ctrl + C
param([switch]$Once)
$root = Join-Path $PSScriptRoot 'runs_leak'
do {
    $rows = foreach ($s in 42, 1, 2) { foreach ($sp in 'random', 'id') {
        $d = Join-Path $root "$sp\seed$s\cnn_transfer"
        $h = @(); if (Test-Path "$d\history.csv") { $h = @(Import-Csv "$d\history.csv") }
        $f1 = ''; $state = 'bekliyor'
        if (Test-Path "$d\results.json") {
            $r = Get-Content "$d\results.json" -Raw -Encoding UTF8 | ConvertFrom-Json
            $f1 = '{0:N3}' -f $r.test.macro_f1; $state = 'BITTI'
        } elseif ($h.Count -or (Test-Path "$d\train.log")) { $state = 'basladi' }
        $best = ''; if ($h.Count) { $best = '{0:N3}' -f ($h | ForEach-Object { [double]$_.val_macro_f1 } | Measure-Object -Maximum).Maximum }
        [pscustomobject]@{ Bolme = $sp; Seed = $s; Epoch = "$($h.Count)/40"; EnIyiVal = $best; TestF1 = $f1; Durum = $state }
    } }
    $log = Get-ChildItem $root -Recurse -Filter train.log -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $Once) { Clear-Host }
    "Sizinti deneyi (transfer CNN)   $(Get-Date -Format HH:mm:ss)   GPU: $(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu --format=csv,noheader) (sicaklik C, kullanim)"
    "Asil bolme (karsilastirma): test Macro-F1 0,737 +- 0,001"
    $rows | Format-Table -AutoSize | Out-String
    if ($log) {
        "Son satirlar: $($log.Directory.Parent.Parent.Name)\$($log.Directory.Parent.Name)"
        Get-Content $log.FullName -Encoding UTF8 | Select-String '^epoch|^TEST|Error' | Select-Object -Last 6 | ForEach-Object { $_.Line }
    }
    if (-not $Once) { Start-Sleep 10 }
} until ($Once)
