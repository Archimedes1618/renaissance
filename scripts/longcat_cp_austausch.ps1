# Austausch-Messung fuer Context Parallel (scripts\longcat_cp_austausch.py): Rolle b auf Karte 1 im Hintergrund,
# Rolle a auf Karte 0. Beide Karten muessen frei sein. Verbindung nur ueber 127.0.0.1, Schluessel je Start neu.
# Beispiel: scripts\longcat_cp_austausch.ps1 -Teile pin
param([string[]]$Teile = @(), [int]$Port = 47621)
$env:FT_CP_PORT = "$Port"
$env:FT_CP_SCHLUESSEL = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
$log = Join-Path $env:TEMP "longcat_cp_b.log"
$argumente = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSScriptRoot\auf_karte.ps1`"", "-Karte", "1",
               "-Skript", "longcat_cp_austausch.py")
if ($Teile.Count) { $argumente += @("-Teile", ($Teile -join ",")) }
$env:FT_CP_ROLLE = "b"
$b = Start-Process powershell -ArgumentList $argumente -NoNewWindow -PassThru -RedirectStandardOutput $log `
    -RedirectStandardError "$log.err"
$env:FT_CP_ROLLE = "a"
try {
    & "$PSScriptRoot\auf_karte.ps1" -Karte 0 -Skript longcat_cp_austausch.py -Teile $Teile
} finally {
    if (-not $b.WaitForExit(120000)) { "Rolle b reagiert nicht, wird beendet"; Stop-Process -Id $b.Id -Force }
    Get-Content $log | ForEach-Object { "b: $_" }
}
