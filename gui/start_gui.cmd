@echo off
rem Startet die Steuer-GUI fuer den flux-train API-Server (als normaler Benutzer, nicht als Administrator).
start "" "C:\flux-train\venv-gui\Scripts\pythonw.exe" "C:\flux-train\gui\flux_server_gui.py"
