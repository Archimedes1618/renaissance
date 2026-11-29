"""profil_schritt.py mit eingeschaltetem Turbomodus (flash_gfx906.TURBO = True), Ausgabe output\\profil_schritt_turbo.txt.
Start: scripts\\profil_schritt.ps1 -Karte 1 -Skript profil_turbo.py   (mit $env:FT_FLASH_AVANTI128 = 'v6')"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_gfx906  # noqa: E402
import profil_schritt  # noqa: E402

flash_gfx906.TURBO = True
profil_schritt.main()
os.replace(r"C:\flux-train\output\profil_schritt.txt", r"C:\flux-train\output\profil_schritt_turbo.txt")
