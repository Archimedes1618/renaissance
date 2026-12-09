"""Sichert Quellcode, Skripte, Patches und Konfigurationen dieses Repositorys als ZIP (ohne venvs, Modelle, Caches).
Aufruf: python backup_quellen.py <ziel.zip>"""
import os
import sys
import zipfile

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDNER = ["scripts", "third_party", "phase-b", "musubi-tuner", "dataset", "zluda", "api"]
EINZELN = [
    "README.md",
    r"venv-zluda\Lib\site-packages\sitecustomize.py",
    r"venv-rocm\Lib\site-packages\sitecustomize.py",
    r"venv-zluda\pyvenv.cfg",
    r"venv-rocm\pyvenv.cfg",
]
AUSLASSEN = ("__pycache__", ".git", "_cache")  # Teile von Pfadsegmenten, die nicht gesichert werden
# api: erzeugte Bilder, Referenzbilder, hochgeladene LoRAs, Logs und Testbilder nicht sichern
AUSLASSEN_API = {"outputs", "refs", "loras", "logs", "test_output"}

ziel = sys.argv[1]
n, groesse = 0, 0
with zipfile.ZipFile(ziel, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for o in ORDNER:
        for wurzel, dirs, dateien in os.walk(os.path.join(WURZEL, o)):
            dirs[:] = [d for d in dirs if not any(a in d for a in AUSLASSEN)
                       and not (o == "api" and wurzel == os.path.join(WURZEL, "api") and d in AUSLASSEN_API)]
            for d in dateien:
                p = os.path.join(wurzel, d)
                z.write(p, os.path.relpath(p, WURZEL))
                n += 1
                groesse += os.path.getsize(p)
    for e in EINZELN:
        p = os.path.join(WURZEL, e)
        if os.path.exists(p):
            z.write(p, e)
            n += 1
            groesse += os.path.getsize(p)
    # Paketlisten der venvs (zum Neuaufsetzen)
    for venv in ("venv-zluda", "venv-rocm"):
        site = os.path.join(WURZEL, venv, "Lib", "site-packages")
        pakete = sorted(d[:-len(".dist-info")] for d in os.listdir(site) if d.endswith(".dist-info"))
        z.writestr(f"{venv}-pakete.txt", "\n".join(pakete) + "\n")
        n += 1
print(f"{n} Dateien, {groesse / 2**20:.1f} MB unkomprimiert -> {ziel} ({os.path.getsize(ziel) / 2**20:.1f} MB)")
