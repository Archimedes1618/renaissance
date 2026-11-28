# Startet den flux-train API-Server (Einstellungen: C:\flux-train\api\config.json).
# Der Server startet je MI50 einen Worker ueber ZLUDA; Laden dauert ca. 1-2 Minuten.
# Beenden: Strg+C in diesem Fenster (die Worker werden mit beendet).
$env:PYTHONUNBUFFERED = '1'
Remove-Item Env:FT_ZLUDA -ErrorAction SilentlyContinue   # der Server selbst nutzt keine GPU
& C:\flux-train\venv-zluda\Scripts\python.exe C:\flux-train\api\server.py
