# Schreibt alle N Sekunden den belegten dedizierten GPU-Speicher des groessten Python-Prozesses mit.
param([int]$Sekunden = 600, [int]$Intervall = 3, [string]$Datei)
$ende = (Get-Date).AddSeconds($Sekunden)
while ((Get-Date) -lt $ende) {
    $p = Get-Process python -ErrorAction SilentlyContinue | Sort-Object WorkingSet64 -Descending | Select-Object -First 1
    if ($p) {
        $c = Get-Counter "\GPU Process Memory(pid_$($p.Id)*)\Dedicated Usage" -ErrorAction SilentlyContinue
        $gb = ($c.CounterSamples | Measure-Object CookedValue -Sum).Sum / 1GB
        "{0:HH:mm:ss} {1:N2}" -f (Get-Date), $gb | Add-Content $Datei
    }
    Start-Sleep $Intervall
}
