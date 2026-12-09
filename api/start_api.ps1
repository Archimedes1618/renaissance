# Startet den API-Server (Einstellungen: api\config.json neben diesem Skript).
# Der Server startet je MI50 einen Worker ueber ZLUDA; Laden dauert ca. 1-2 Minuten.
# Beenden: Strg+C in diesem Fenster (die Worker werden mit beendet).
$env:PYTHONUNBUFFERED = '1'
Remove-Item Env:FT_ZLUDA -ErrorAction SilentlyContinue   # der Server selbst nutzt keine GPU
$wurzel = Split-Path $PSScriptRoot -Parent
& (Join-Path $wurzel 'venv-zluda\Scripts\python.exe') (Join-Path $PSScriptRoot 'server.py')
