# Steuer-GUI für den API-Server

Windows-Oberfläche für `C:\flux-train\api` (seit 28.11.2026). Damit muss der Server nicht mehr über die
Konsole gesteuert werden.

**Start:** `FLUX MI50 Server.lnk` in diesem Ordner, auch zum Anheften an Start/Taskleiste, oder `start_gui.cmd`.
Immer als normaler Benutzer starten, nie als Administrator.

## Funktionen

- **Starten / Beenden / Neu starten:**
  - Der Server läuft ohne Konsolenfenster. Seine Konsolenausgabe steht in `api\logs\server_konsole.log`.
  - Beendet wird sauber über `POST /api/admin/shutdown`. Das geht nur von diesem Rechner, nur mit API-Schlüssel
    und mit einem Steuer-Token, das die GUI beim Start setzt (`FT_API_CONTROL_TOKEN`). Reagiert der Server nicht,
    beendet die GUI ihn nach 45 s hart, und die Worker enden mit ihm (Job-Objekt).
  - Schließt man die GUI, darf der Server weiterlaufen. Beim nächsten Öffnen übernimmt die GUI ihn wieder. PID und
    Token stehen in `%LOCALAPPDATA%\flux-train-gui\gui.json`.
  - Ein Server, der in einer Konsole gestartet wurde (`api\start_api.ps1`), wird nur angezeigt. Beenden geht dann
    in seinem Fenster mit Strg+C.
- **Karten-Anzeige** je MI50:
  - Zustand (lädt / wärmt auf / bereit / rechnet) und VRAM.
  - Schrittfortschritt, Restzeit, LoRA und Größe des laufenden Bildes.
  - Temperaturen (Rand, Hotspot, HBM), Takt, Last und Leistung über ADL, nur lesend.
  - Seit 02.12.2026 mitgeschrieben (solange die Sensoranzeige an ist): `api\logs\sensoren_JJJJ-MM-TT.csv`, alle
    4 s eine Zeile je Karte mit Worker, Zustand und Auftrag, 14 Tage aufbewahrt. Steht eine Karte länger als 1 min
    über 90 % Last und 40 W, ohne dass ein Worker auf ihr rechnet, kommt ein Eintrag in
    `api\logs\sensoren_auffaellig.log` (Protokoll „Karten: Last ohne Auftrag“), ebenso wenn sie wieder ruhig ist.
    Anlass: Am 02.12.2026 hing die Karte auf Bus 13 ohne Prozess bei 100 %, 1720 MHz und 50 W. Nur ein Neustart half.
- **Einstellungen:** schreiben in `api\config.json`. Vorher wird `config.json.bak` angelegt. API-Schlüssel und
  andere Felder bleiben erhalten.
  - Karten: nur MI50 #1, nur #2 oder beide. Eine abgewählte Karte lädt kein Modell.
  - Präzision (mixed/fp32), Erreichbarkeit (Heimnetz/nur lokal), Port.
  - Adapterordner, LoRA-Cache, VRAM-Reserve, Standardwerte.
  - Mit „Speichern und Server neu starten“ gilt alles sofort.
- **Aufträge:** Jobs mit Abbrechen, Fortsetzen und Entfernen.
- **Adapter:** alle LoRA-ids mit Suche und „id kopieren“.
- **Testbild:** Prompt, LoRA, 512/1024 px, Seed, Schritte (Standard 20), optional ein Referenzbild. Das Ergebnis
  wird pixelgenau angezeigt.
- **Protokoll:** `server.log`, `worker0.log`, `worker1.log`, `server_konsole.log`, `sensoren_auffaellig.log`.
- „Adresse kopieren“ und „API-Schlüssel kopieren“ (in die Zwischenablage, der Schlüssel wird nicht angezeigt).

## Technik

- Python-Umgebung: `C:\flux-train\venv-gui` (PySide6 6.12, requests). Getrennt von den Trainings-venvs.
- `flux_server_gui.py`: Oberfläche, Server-Steuerung, Abfrage-Thread (alle 2 s Status, alle 4 s Sensoren).
- `sensoren.py`: ADL-Sensoren mit eigenem Kontext, gleiche Werte wie `scripts\gpu_sensoren.py`; `Mitschrift`
  schreibt die CSV und die Auffälligkeiten.
- Selbsttest ohne Fenster: `venv-gui\Scripts\python.exe gui\flux_server_gui.py --screenshot bild.png --tab 0`.
