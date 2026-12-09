@echo off
rem Startet die Steuer-GUI fuer den flux-train API-Server (als normaler Benutzer, nicht als Administrator).
start "" "%~dp0..\venv-gui\Scripts\pythonw.exe" "%~dp0flux_server_gui.py"
