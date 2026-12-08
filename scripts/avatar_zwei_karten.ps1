# LongCat-Avatar (api\test_avatar.py) mit Context Parallel auf zwei Karten: Rang 1 im Hintergrund auf -Helfer, Rang 0
# (Text, Ton, Ausgaben) auf -Karte. Beide Karten muessen frei sein. Austausch ueber den Arbeitsspeicher
# (scripts\host_dist.py), Verbindung nur ueber 127.0.0.1 mit einem je Start neu erzeugten Schluessel.
# Die FT_AV_*-Umgebung (Bild, Ton, Abschnitte, Stufe, Name) vorher setzen.
# Beispiel: $env:FT_AV_SEGMENTE = "2"; scripts\avatar_zwei_karten.ps1
param([int]$Karte = 0, [int]$Helfer = 1, [int]$Port = 47631, [string]$HelferLog = "")
$env:FT_AV_CP_PORT = "$Port"
$env:FT_AV_CP_SCHLUESSEL = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
if (-not $HelferLog) { $HelferLog = Join-Path $env:TEMP "avatar_rang1.log" }
$env:FT_AV_CP_RANG = "1"
$h = Start-Process powershell -NoNewWindow -PassThru -RedirectStandardOutput $HelferLog -RedirectStandardError "$HelferLog.err" `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSScriptRoot\auf_karte.ps1`"", "-Karte",
                    "$Helfer", "-Skript", "..\api\test_avatar.py")
$env:FT_AV_CP_RANG = "0"
try {
    & "$PSScriptRoot\auf_karte.ps1" -Karte $Karte -Skript ..\api\test_avatar.py
} finally {
    if (-not $h.WaitForExit(120000)) { "Rang 1 reagiert nicht, wird beendet"; Stop-Process -Id $h.Id -Force }
    Remove-Item Env:FT_AV_CP_RANG, Env:FT_AV_CP_PORT, Env:FT_AV_CP_SCHLUESSEL -ErrorAction SilentlyContinue
    Get-Content $HelferLog | Where-Object { "$_" -notmatch "Compilation is in progress" } | ForEach-Object { "Rang 1: $_" }
}
