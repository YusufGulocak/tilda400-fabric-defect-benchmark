# Lokal egitimleri izler (yalnizca okur, egitimi etkilemez). Cikis: Ctrl + C
param([switch]$Once)
$root = Join-Path $PSScriptRoot 'runs_final'
do {
    $rows = foreach ($s in 42, 1, 2) { foreach ($m in 'cnn_scratch', 'cnn_transfer') {
        $d = Join-Path $root "seed$s\$m"
        $h = @(); if (Test-Path "$d\history.csv") { $h = @(Import-Csv "$d\history.csv") }
        $f1 = ''; $state = 'bekliyor'
        if (Test-Path "$d\results.json") {
            $r = Get-Content "$d\results.json" -Raw -Encoding UTF8 | ConvertFrom-Json
            $f1 = '{0:N3}' -f $r.test.macro_f1; $state = 'BITTI'
        } elseif ($h.Count -or (Test-Path "$d\train.log")) { $state = 'basladi' }
        $best = ''; if ($h.Count) { $best = '{0:N3}' -f ($h | ForEach-Object { [double]$_.val_macro_f1 } | Measure-Object -Maximum).Maximum }
        [pscustomobject]@{ Model = $m; Seed = $s; Epoch = "$($h.Count)/40"; EnIyiVal = $best; TestF1 = $f1; Durum = $state }
    } }
    $log = Get-ChildItem $root -Recurse -Filter train.log | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $Once) { Clear-Host }
    "Lokal egitimler   $(Get-Date -Format HH:mm:ss)   GPU: $(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu --format=csv,noheader) (sicaklik C, kullanim)"
    $rows | Format-Table -AutoSize | Out-String
    "Son satirlar: $($log.Directory.Parent.Name)\$($log.Directory.Name)"
    Get-Content $log.FullName -Encoding UTF8 | Select-String '^epoch|^TEST|Error' | Select-Object -Last 6 | ForEach-Object { $_.Line }
    if (-not $Once) { Start-Sleep 10 }
} until ($Once)
