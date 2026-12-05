"""Steuer-GUI fuer den flux-train API-Server (FLUX.2 klein auf den MI50).

Startet, beendet und startet den Server neu, stellt config.json ein (Karten, Praezision, Erreichbarkeit,
Adapterordner ...), zeigt je Karte Zustand, Fortschritt und Sensoren, Auftraege, Adapter, Logs und erzeugt Testbilder.
Start: C:\\flux-train\\gui\\start_gui.cmd  (nicht als Administrator)
"""
import base64
import ctypes
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from ctypes import wintypes

import requests
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QThread, QTimer, Signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sensoren  # noqa: E402

FLUX = r"C:\flux-train"
API_DIR = os.path.join(FLUX, "api")
CONFIG_PFAD = os.path.join(API_DIR, "config.json")
LOG_DIR = os.path.join(API_DIR, "logs")
SERVER_PY = os.path.join(API_DIR, "server.py")
SERVER_PYTHON = os.path.join(FLUX, "venv-zluda", "Scripts", "python.exe")
GUI_DIR = os.path.join(os.environ.get("LOCALAPPDATA", FLUX), "flux-train-gui")
GUI_ZUSTAND = os.path.join(GUI_DIR, "gui.json")
KARTEN = [(0, 16, "MI50 #1"), (1, 13, "MI50 #2")]  # HIP-Index -> PCI-Bus (fest, siehe api\README.md)
LAUF_PROMPT = ("A pixel art spritesheet of an old wizard with a long white beard and a purple robe on a solid magenta "
               "background. The spritesheet is a 3 by 3 grid of three rows of three frames - first row is 3 walking "
               "frames facing down, second row is 3 walking frames facing right, third row is 3 walking frames back "
               "view facing up.")

# ------------------------------------------------------------------------------------------------ Farben / Stil
C = {"bg": "#1e1f22", "panel": "#2b2d31", "panel2": "#313338", "rand": "#3f4147", "text": "#e3e5e8",
     "dim": "#9aa0a6", "rot": "#a4161a", "rot_hell": "#c1121f", "rot_dunkel": "#6e0f12", "gruen": "#3ba55d",
     "gelb": "#d4a72c", "blau": "#4e8bd6"}

STIL = f"""
* {{ font-family: 'Segoe UI'; font-size: 10pt; color: {C['text']}; }}
QMainWindow, QWidget#wurzel {{ background: {C['bg']}; }}
QWidget {{ background: transparent; }}
QFrame#karte, QFrame#kopf, QGroupBox {{ background: {C['panel']}; border: 1px solid {C['rand']}; border-radius: 8px; }}
QGroupBox {{ margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {C['dim']}; }}
QLabel#titel {{ font-size: 15pt; font-weight: 600; }}
QLabel#untertitel, QLabel.dim {{ color: {C['dim']}; }}
QLabel#kartentitel {{ font-size: 11pt; font-weight: 600; }}
QLabel#banner {{ background: {C['rot_dunkel']}; border: 1px solid {C['rot']}; border-radius: 6px; padding: 6px 10px; }}
QPushButton {{ background: {C['panel2']}; border: 1px solid {C['rand']}; border-radius: 6px; padding: 6px 14px; }}
QPushButton:hover {{ border-color: {C['rot_hell']}; }}
QPushButton:disabled {{ color: #5c5f66; border-color: #2f3136; }}
QPushButton#primaer {{ background: {C['rot']}; border: 1px solid {C['rot_hell']}; font-weight: 600; }}
QPushButton#primaer:hover {{ background: {C['rot_hell']}; }}
QPushButton#primaer:disabled {{ background: #34282a; border-color: #4a3436; color: #7d6a6b; font-weight: 600; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; }}
QTabWidget::pane {{ background: {C['panel']}; border: 1px solid {C['rand']}; border-radius: 8px; top: -1px; }}
QTabBar::tab {{ background: {C['bg']}; border: 1px solid {C['rand']}; border-bottom: none; padding: 7px 16px;
               border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; color: {C['dim']}; }}
QTabBar::tab:selected {{ background: {C['panel']}; color: {C['text']}; border-top: 2px solid {C['rot']}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QListWidget, QTableWidget {{
    background: {C['bg']}; border: 1px solid {C['rand']}; border-radius: 5px; padding: 4px;
    selection-background-color: {C['rot']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {C['rot']}; }}
QComboBox QAbstractItemView {{ background: {C['panel2']}; selection-background-color: {C['rot']}; }}
QHeaderView::section {{ background: {C['panel2']}; border: none; border-right: 1px solid {C['rand']};
                        padding: 5px; color: {C['dim']}; }}
QTableWidget {{ gridline-color: {C['rand']}; }}
QProgressBar {{ background: {C['bg']}; border: 1px solid {C['rand']}; border-radius: 5px; height: 16px;
                text-align: center; color: {C['text']}; }}
QProgressBar::chunk {{ background: {C['rot']}; border-radius: 4px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; border: 1px solid {C['rand']};
                                                 background: {C['bg']}; border-radius: 3px; }}
QCheckBox::indicator:checked {{ background: {C['rot']}; border-color: {C['rot_hell']}; }}
QScrollBar:vertical {{ background: {C['bg']}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {C['rand']}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: {C['bg']}; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {C['rand']}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QToolTip {{ background: {C['panel2']}; border: 1px solid {C['rot']}; color: {C['text']}; }}
"""


# ------------------------------------------------------------------------------------------------ Hilfen
def lies_json(pfad, standard):
    try:
        with open(pfad, encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return standard


def schreibe_json(pfad, daten, sicherung=False):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    if sicherung and os.path.exists(pfad):
        shutil.copy2(pfad, pfad + ".bak")
    tmp = pfad + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(daten, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, pfad)


def ist_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except OSError:
        return False


def heimnetz_ip():
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip.startswith(("192.168.", "10.", "172.")):
                return ip
    except OSError:
        pass
    return None


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenProcess.restype = wintypes.HANDLE
SYNCHRONIZE, PROCESS_TERMINATE, PROCESS_QUERY_LIMITED = 0x00100000, 0x0001, 0x1000


def prozess_laeuft(pid):
    if not pid:
        return False
    h = _k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED, False, int(pid))
    if not h:
        return False
    try:
        return _k32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT = laeuft noch
    finally:
        _k32.CloseHandle(h)


def warte_auf_ende(pid, sekunden):
    h = _k32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not h:
        return True
    try:
        return _k32.WaitForSingleObject(h, int(sekunden * 1000)) == 0
    finally:
        _k32.CloseHandle(h)


def beende_hart(pid):
    h = _k32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
    if h:
        _k32.TerminateProcess(h, 1)
        _k32.CloseHandle(h)


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


_k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE


def eltern_pid(pid):
    """PID des Elternprozesses oder None. Noetig, weil venv-zluda\\Scripts\\python.exe nur ein Starter ist:
    er startet python312\\python.exe als Kindprozess, und der eigentliche Server meldet dessen PID."""
    snap = _k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return None
    try:
        e = _PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = _k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.th32ProcessID == int(pid):
                return e.th32ParentProcessID
            ok = _k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        _k32.CloseHandle(snap)
    return None


def dauer(s):
    if s is None:
        return "–"
    s = int(s)
    return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


# ------------------------------------------------------------------------------------------------ Server-Steuerung
class Steuerung(QtCore.QObject):
    """Startet/beendet den Server-Prozess. PID und Steuer-Token stehen in %LOCALAPPDATA%\\flux-train-gui\\gui.json,
    damit die GUI einen von ihr gestarteten Server auch nach einem Neustart der GUI wieder steuern kann."""
    meldung = Signal(str)
    fertig = Signal()

    def __init__(self, gui_zustand):
        super().__init__()
        self.gz = gui_zustand
        self.beschaeftigt = False

    def eigen(self, health):
        """Server von dieser GUI gestartet? gz["pid"] ist der venv-Starter, health["pid"] der echte Server
        (sein Kindprozess). Das Ergebnis je Server-PID wird gemerkt, damit nicht alle 2 s gesucht wird."""
        if not (health and health.get("controlled") and self.gz.get("token") and self.gz.get("pid")):
            return False
        spid = health.get("pid")
        if spid in (self.gz.get("pid"), self.gz.get("server_pid")):
            return True
        if getattr(self, "_fremd_pid", None) == spid:
            return False
        if eltern_pid(spid) == self.gz.get("pid"):
            self.gz["server_pid"] = spid
            self.gz.speichern()
            return True
        self._fremd_pid = spid
        return False

    def _cfg(self):
        return lies_json(CONFIG_PFAD, {})

    def _health(self, port):
        try:
            return requests.get(f"http://127.0.0.1:{port}/api/health", timeout=2).json()
        except (requests.RequestException, ValueError):
            return None

    def starten(self):
        self._im_hintergrund(self._starten)

    def beenden(self):
        self._im_hintergrund(self._beenden)

    def neustart(self):
        self._im_hintergrund(lambda: self._beenden() and self._starten())

    def _im_hintergrund(self, fn):
        if self.beschaeftigt:
            return
        self.beschaeftigt = True

        def lauf():
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                self.meldung.emit(f"Fehler: {e}")
            finally:
                self.beschaeftigt = False
                self.fertig.emit()

        threading.Thread(target=lauf, daemon=True).start()

    def _starten(self):
        cfg = self._cfg()
        port = int(cfg.get("port", 8888))
        if ist_admin():
            self.meldung.emit("Nicht gestartet: Die GUI laeuft als Administrator. Bitte als normaler Benutzer starten.")
            return False
        if not cfg.get("gpus"):
            self.meldung.emit("Nicht gestartet: In den Einstellungen ist keine Karte ausgewaehlt.")
            return False
        if self._health(port):
            self.meldung.emit(f"Auf Port {port} laeuft bereits ein Server.")
            return False
        token = secrets.token_urlsafe(24)
        env = dict(os.environ)
        env.pop("FT_ZLUDA", None)  # der Server selbst nutzt keine GPU
        env.update({"PYTHONUNBUFFERED": "1", "FT_API_CONTROL_TOKEN": token})
        os.makedirs(LOG_DIR, exist_ok=True)
        konsole = open(os.path.join(LOG_DIR, "server_konsole.log"), "a", encoding="utf-8")
        konsole.write(f"\n===== Start durch die GUI {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        konsole.flush()
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen([SERVER_PYTHON, SERVER_PY], cwd=API_DIR, env=env, stdout=konsole,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
        konsole.close()
        self.gz.update(pid=proc.pid, server_pid=None, token=token)
        self._fremd_pid = None
        self.gz.speichern()
        self.meldung.emit(f"Server gestartet (PID {proc.pid}), Karten werden geladen ...")
        for _ in range(60):  # bis die API antwortet; das Laden der Karten dauert danach noch ~1 min
            if proc.poll() is not None:
                self.meldung.emit("Server hat sich sofort beendet - siehe Protokoll > Konsole.")
                return False
            if self._health(port):
                return True
            time.sleep(1)
        return True

    def _beenden(self):
        cfg = self._cfg()
        port = int(cfg.get("port", 8888))
        h = self._health(port)
        pid = self.gz.get("pid")
        if not self.eigen(h):
            if h:
                self.meldung.emit("Dieser Server wurde nicht von der GUI gestartet - bitte in seinem Fenster mit "
                                  "Strg+C beenden.")
                return False
            return True  # laeuft nicht
        self.meldung.emit("Server wird beendet ...")
        try:
            requests.post(f"http://127.0.0.1:{port}/api/admin/shutdown", timeout=5,
                          headers={"Authorization": f"Bearer {cfg.get('api_key', '')}",
                                   "x-control-token": self.gz.get("token")})
        except requests.RequestException:
            pass
        spid = h.get("pid") or pid  # der echte Server; der Starter (pid) endet mit ihm
        if not warte_auf_ende(spid, 45):
            self.meldung.emit("Server reagiert nicht - wird hart beendet (Worker enden mit ihm).")
            beende_hart(spid)
            warte_auf_ende(spid, 10)
        warte_auf_ende(pid, 10)
        for _ in range(20):  # Port wieder frei?
            if not self._health(port):
                break
            time.sleep(0.5)
        self.gz.update(pid=None, server_pid=None, token=None)
        self.gz.speichern()
        self.meldung.emit("Server beendet.")
        return True


class GuiZustand(dict):
    def __init__(self):
        super().__init__(lies_json(GUI_ZUSTAND, {}))

    def speichern(self):
        schreibe_json(GUI_ZUSTAND, dict(self))


# ------------------------------------------------------------------------------------------------ Abfrage-Thread
class Abfrager(QThread):
    daten = Signal(dict)

    def __init__(self, sensoren_an):
        super().__init__()
        self.sensoren_an = sensoren_an
        self._stop = False
        self._sens = None
        self.jetzt = threading.Event()

    def stoppen(self):
        self._stop = True
        self.jetzt.set()

    def run(self):
        zaehler = 0
        while not self._stop:
            cfg = lies_json(CONFIG_PFAD, {})
            port, key = int(cfg.get("port", 8888)), cfg.get("api_key", "")
            basis, hdr = f"http://127.0.0.1:{port}", {"Authorization": f"Bearer {key}"}
            d = {"zeit": time.time(), "cfg": cfg}
            try:
                d["health"] = requests.get(basis + "/api/health", timeout=2).json()
                d["status"] = requests.get(basis + "/api/inference/images/status", headers=hdr, timeout=3).json()
                if zaehler % 3 == 0:
                    d["jobs"] = requests.get(basis + "/api/jobs", headers=hdr, timeout=3).json().get("jobs", [])
            except (requests.RequestException, ValueError):
                d["health"] = None
            if self.sensoren_an and zaehler % 2 == 0:
                if self._sens is None:
                    self._sens = sensoren.Sensoren()
                    self._mitschrift = sensoren.Mitschrift(LOG_DIR)
                d["sensoren"] = self._sens.lesen() if not self._sens.fehler else {}
                # Mitschrift (logs\sensoren_*.csv, sensoren_auffaellig.log) mit dem Auftrag je Karte
                je_bus = None
                if d.get("health") and isinstance(d.get("status"), dict):
                    je_bus = {int(w["pci_bus"]): (w.get("id"), w.get("state"), w.get("task"))
                              for w in d["status"].get("workers", []) if str(w.get("pci_bus", "")).isdigit()}
                try:
                    self._mitschrift.schreibe(d["sensoren"], je_bus)
                except OSError:
                    pass
            self.daten.emit(d)
            zaehler += 1
            self.jetzt.wait(2.0)
            self.jetzt.clear()


# ------------------------------------------------------------------------------------------------ Bausteine
def knopf(text, primaer=False, tip=None):
    b = QtWidgets.QPushButton(text)
    if primaer:
        b.setObjectName("primaer")
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def dim(text=""):
    lbl = QtWidgets.QLabel(text)
    lbl.setProperty("class", "dim")
    lbl.setStyleSheet(f"color: {C['dim']};")
    return lbl


class Punkt(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(12, 12)
        self.farbe("dim")

    def farbe(self, name):
        self.setStyleSheet(f"background: {C.get(name, name)}; border-radius: 6px;")


class KartenWidget(QtWidgets.QFrame):
    def __init__(self, index, bus, name):
        super().__init__()
        self.setObjectName("karte")
        self.index, self.bus = index, bus
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        kopf = QtWidgets.QHBoxLayout()
        self.punkt = Punkt()
        titel = QtWidgets.QLabel(f"{name}")
        titel.setObjectName("kartentitel")
        kopf.addWidget(self.punkt)
        kopf.addWidget(titel)
        kopf.addWidget(dim(f"PCI-Bus {bus} · HIP {index}"))
        kopf.addStretch()
        self.zustand = QtWidgets.QLabel("–")
        kopf.addWidget(self.zustand)
        lay.addLayout(kopf)
        self.sensor = dim("Sensoren: –")
        self.vram = dim("VRAM: –")
        lay.addWidget(self.sensor)
        lay.addWidget(self.vram)
        self.balken = QtWidgets.QProgressBar()
        self.balken.setRange(0, 100)
        self.balken.setValue(0)
        self.balken.setFormat("")
        lay.addWidget(self.balken)
        self.auftrag = dim("")
        self.auftrag.setWordWrap(True)
        lay.addWidget(self.auftrag)

    def setze(self, worker, sensor, aktiv):
        if sensor:
            self.sensor.setText(f"Rand {sensor['rand']} °C · Hotspot {sensor['hotspot']} °C · HBM {sensor['hbm']} °C"
                                f"   |   {sensor['takt']} MHz · {sensor['last']} % · {sensor['leistung']} W")
        if not aktiv:
            self.punkt.farbe("dim")
            self.zustand.setText("nicht ausgewählt")
            self.vram.setText("VRAM: –")
            self.balken.setValue(0)
            self.balken.setFormat("")
            self.auftrag.setText("In den Einstellungen abgewählt – lädt kein Modell.")
            return
        if not worker:
            self.punkt.farbe("dim")
            self.zustand.setText("aus")
            self.vram.setText("VRAM: –")
            self.balken.setValue(0)
            self.balken.setFormat("")
            self.auftrag.setText("")
            return
        st = worker.get("state")
        text = {"starting": "startet", "loading": "lädt Modelle", "warmup": "wärmt auf", "ready": "bereit",
                "busy": "rechnet", "stopped": "gestoppt", "disabled": "deaktiviert (zu viele Fehler)"}.get(st, st)
        self.zustand.setText(text)
        self.punkt.farbe({"ready": "gruen", "busy": "rot_hell", "disabled": "rot"}.get(st, "gelb"))
        vram = worker.get("vram_used_gb")
        self.vram.setText(f"VRAM nach dem Laden: {vram} GB · Präzision {worker.get('precision', '–')}" if vram
                          else "VRAM: –")
        cur = worker.get("current")
        if st == "busy" and cur:
            total = cur.get("total") or 1
            schritt = cur.get("step") or 0
            phase = cur.get("phase") or ""
            self.balken.setValue(int(100 * schritt / total) if phase == "denoise" else 0)
            self.balken.setFormat(f"Schritt {schritt}/{total}" if phase == "denoise" else phase)
            lora = ", ".join(cur.get("loras") or []) or "ohne LoRA"
            ref = " · mit Referenz" if cur.get("reference") else ""
            self.auftrag.setText(f"{cur.get('width')}×{cur.get('height')} px · Seed {cur.get('seed')}{ref} · "
                                 f"noch {dauer(cur.get('eta_seconds'))}\n{lora}")
        else:
            self.balken.setValue(0)
            self.balken.setFormat("")
            self.auftrag.setText("")


# ------------------------------------------------------------------------------------------------ Einstellungen
class EinstellungenSeite(QtWidgets.QWidget):
    gespeichert = Signal(bool)  # True = danach neu starten

    def __init__(self, gz):
        super().__init__()
        self.gz = gz
        aussen = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        inhalt = QtWidgets.QWidget()
        scroll.setWidget(inhalt)
        aussen.addWidget(scroll)
        lay = QtWidgets.QVBoxLayout(inhalt)

        g = QtWidgets.QGroupBox("Karten (je Karte ein Worker, ~22 GB Modell im Grafikspeicher)")
        gl = QtWidgets.QHBoxLayout(g)
        self.karten = {}
        for idx, bus, name in KARTEN:
            cb = QtWidgets.QCheckBox(f"{name}  (PCI-Bus {bus})")
            self.karten[idx] = cb
            gl.addWidget(cb)
        gl.addStretch()
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Server")
        f = QtWidgets.QFormLayout(g)
        self.praezision = QtWidgets.QComboBox()
        self.praezision.addItem("mixed – fp32-Gewichte, fp16-Rechnung (Standard, schneller)", "mixed")
        self.praezision.addItem("fp32 – volle Genauigkeit (~30 % langsamer)", "fp32")
        f.addRow("Präzision", self.praezision)
        self.host = QtWidgets.QComboBox()
        self.host.addItem("Heimnetz (0.0.0.0) – auch andere Rechner im Netz", "0.0.0.0")
        self.host.addItem("Nur dieser Rechner (127.0.0.1)", "127.0.0.1")
        f.addRow("Erreichbar für", self.host)
        self.port = QtWidgets.QSpinBox()
        self.port.setRange(1024, 65535)
        f.addRow("Port", self.port)
        self.lora_cache = QtWidgets.QSpinBox()
        self.lora_cache.setRange(1, 4)
        self.lora_cache.setToolTip("So viele LoRAs bleiben je Karte geladen (Wechsel ohne Nachladen).")
        f.addRow("LoRAs im Speicher je Karte", self.lora_cache)
        self.reserve = QtWidgets.QDoubleSpinBox()
        self.reserve.setRange(0.5, 8.0)
        self.reserve.setSingleStep(0.5)
        self.reserve.setSuffix(" GB")
        self.reserve.setToolTip("Grafikspeicher, den PyTorch nicht nutzt. Zu klein: Treiber lagert in den RAM aus "
                                "(System wird zäh).")
        f.addRow("VRAM-Reserve je Karte", self.reserve)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Adapterordner (rekursiv, nur lesend; bei gleicher id gewinnt der obere)")
        gl = QtWidgets.QHBoxLayout(g)
        self.ordner = QtWidgets.QListWidget()
        self.ordner.setMinimumHeight(90)
        gl.addWidget(self.ordner, 1)
        knoepfe = QtWidgets.QVBoxLayout()
        for text, fn in (("Hinzufügen …", self._ordner_dazu), ("Entfernen", self._ordner_weg),
                         ("Nach oben", lambda: self._ordner_schieben(-1)), ("Nach unten", lambda: self._ordner_schieben(1))):
            b = knopf(text)
            b.clicked.connect(fn)
            knoepfe.addWidget(b)
        knoepfe.addStretch()
        gl.addLayout(knoepfe)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Standardwerte für Aufträge ohne eigene Angabe")
        f = QtWidgets.QFormLayout(g)
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(1, 100)
        f.addRow("Schritte", self.steps)
        self.guidance = QtWidgets.QDoubleSpinBox()
        self.guidance.setRange(0.0, 20.0)
        self.guidance.setSingleStep(0.5)
        f.addRow("Guidance", self.guidance)
        self.groesse = QtWidgets.QComboBox()
        for s in (512, 768, 1024):
            self.groesse.addItem(f"{s} × {s}", s)
        f.addRow("Bildgröße", self.groesse)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("Diese GUI")
        gl = QtWidgets.QVBoxLayout(g)
        self.autostart = QtWidgets.QCheckBox("Server beim Öffnen der GUI automatisch starten")
        self.sensoren_an = QtWidgets.QCheckBox("Temperaturen und Takt der Karten anzeigen (ADL, nur lesend; ab "
                                               "nächstem GUI-Start)")
        gl.addWidget(self.autostart)
        gl.addWidget(self.sensoren_an)
        lay.addWidget(g)
        lay.addStretch()

        unten = QtWidgets.QHBoxLayout()
        self.hinweis = dim("")
        unten.addWidget(self.hinweis, 1)
        b = knopf("Verwerfen")
        b.clicked.connect(self.laden)
        unten.addWidget(b)
        b = knopf("Speichern")
        b.clicked.connect(lambda: self.speichern(False))
        unten.addWidget(b)
        self.b_neustart = knopf("Speichern und Server neu starten", primaer=True)
        self.b_neustart.clicked.connect(lambda: self.speichern(True))
        unten.addWidget(self.b_neustart)
        aussen.addLayout(unten)
        self.laden()

    def _ordner_dazu(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Adapterordner wählen", "D:\\")
        if d:
            self.ordner.addItem(os.path.normpath(d))

    def _ordner_weg(self):
        for it in self.ordner.selectedItems():
            self.ordner.takeItem(self.ordner.row(it))

    def _ordner_schieben(self, r):
        i = self.ordner.currentRow()
        j = i + r
        if i < 0 or not 0 <= j < self.ordner.count():
            return
        it = self.ordner.takeItem(i)
        self.ordner.insertItem(j, it)
        self.ordner.setCurrentRow(j)

    def laden(self):
        cfg = lies_json(CONFIG_PFAD, {})
        gpus = cfg.get("gpus", [0, 1])
        for idx, cb in self.karten.items():
            cb.setChecked(idx in gpus)
        self.praezision.setCurrentIndex(max(0, self.praezision.findData(cfg.get("precision", "mixed"))))
        self.host.setCurrentIndex(max(0, self.host.findData(cfg.get("host", "0.0.0.0"))))
        self.port.setValue(int(cfg.get("port", 8888)))
        self.lora_cache.setValue(int(cfg.get("lora_cache_per_worker", 2)))
        self.reserve.setValue(float(cfg.get("vram_reserve_gb", 2.0)))
        self.ordner.clear()
        for d in cfg.get("lora_dirs", []):
            self.ordner.addItem(d)
        dflt = cfg.get("defaults", {})
        self.steps.setValue(int(dflt.get("steps", 20)))
        self.guidance.setValue(float(dflt.get("guidance", 5.0)))
        self.groesse.setCurrentIndex(max(0, self.groesse.findData(int(dflt.get("width", 1024)))))
        self.autostart.setChecked(bool(self.gz.get("autostart", False)))
        self.sensoren_an.setChecked(bool(self.gz.get("sensoren", True)))
        self.hinweis.setText("")

    def speichern(self, neustart):
        gpus = [idx for idx, cb in self.karten.items() if cb.isChecked()]
        if not gpus:
            QtWidgets.QMessageBox.warning(self, "Einstellungen", "Mindestens eine Karte auswählen.")
            return
        cfg = lies_json(CONFIG_PFAD, None)
        if cfg is None:
            QtWidgets.QMessageBox.critical(self, "Einstellungen", f"{CONFIG_PFAD} ist nicht lesbar.")
            return
        cfg.update({"gpus": gpus, "precision": self.praezision.currentData(), "host": self.host.currentData(),
                    "port": self.port.value(), "lora_cache_per_worker": self.lora_cache.value(),
                    "vram_reserve_gb": round(self.reserve.value(), 1),
                    "lora_dirs": [self.ordner.item(i).text() for i in range(self.ordner.count())]})
        dflt = dict(cfg.get("defaults", {}))
        g = self.groesse.currentData()
        dflt.update({"steps": self.steps.value(), "guidance": round(self.guidance.value(), 2), "width": g, "height": g})
        cfg["defaults"] = dflt
        schreibe_json(CONFIG_PFAD, cfg, sicherung=True)  # api_key und unbekannte Schluessel bleiben erhalten
        self.gz.update(autostart=self.autostart.isChecked(), sensoren=self.sensoren_an.isChecked())
        self.gz.speichern()
        self.hinweis.setText(f"Gespeichert {time.strftime('%H:%M:%S')} (Sicherung: config.json.bak)")
        self.gespeichert.emit(neustart)


# ------------------------------------------------------------------------------------------------ Hauptfenster
class Hauptfenster(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.gz = GuiZustand()
        self.steuerung = Steuerung(self.gz)
        self.steuerung.meldung.connect(self.melde)
        self.steuerung.fertig.connect(lambda: self.abfrager.jetzt.set())
        self.letzte = {}
        self.loras = []
        self.setWindowTitle("FLUX MI50 Server")
        self.setWindowIcon(self._icon())
        self.resize(1180, 820)
        if self.gz.get("geometrie"):
            self.restoreGeometry(QtCore.QByteArray.fromBase64(self.gz["geometrie"].encode()))

        wurzel = QtWidgets.QWidget()
        wurzel.setObjectName("wurzel")
        self.setCentralWidget(wurzel)
        lay = QtWidgets.QVBoxLayout(wurzel)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        # Kopfzeile
        kopf = QtWidgets.QFrame()
        kopf.setObjectName("kopf")
        kl = QtWidgets.QHBoxLayout(kopf)
        kl.setContentsMargins(14, 10, 14, 10)
        tl = QtWidgets.QVBoxLayout()
        t = QtWidgets.QLabel("FLUX.2 klein · MI50 Server")
        t.setObjectName("titel")
        tl.addWidget(t)
        self.untertitel = dim("–")
        tl.addWidget(self.untertitel)
        kl.addLayout(tl)
        kl.addStretch()
        self.punkt = Punkt()
        self.zustand = QtWidgets.QLabel("–")
        self.zustand.setStyleSheet("font-weight: 600;")
        kl.addWidget(self.punkt)
        kl.addWidget(self.zustand)
        kl.addSpacing(16)
        self.b_start = knopf("Starten", primaer=True)
        self.b_stop = knopf("Beenden")
        self.b_neu = knopf("Neu starten")
        self.b_start.clicked.connect(self.steuerung.starten)
        self.b_stop.clicked.connect(self._beenden_fragen)
        self.b_neu.clicked.connect(self.steuerung.neustart)
        for b in (self.b_start, self.b_stop, self.b_neu):
            kl.addWidget(b)
        kl.addSpacing(10)
        b = knopf("Adresse kopieren")
        b.clicked.connect(self._adresse_kopieren)
        kl.addWidget(b)
        b = knopf("API-Schlüssel kopieren", tip="Kopiert den Schlüssel aus config.json in die Zwischenablage.")
        b.clicked.connect(self._schluessel_kopieren)
        kl.addWidget(b)
        lay.addWidget(kopf)

        self.banner = QtWidgets.QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        lay.addWidget(self.banner)

        # Karten
        kr = QtWidgets.QHBoxLayout()
        self.karten = {}
        for idx, bus, name in KARTEN:
            w = KartenWidget(idx, bus, name)
            self.karten[idx] = w
            kr.addWidget(w)
        lay.addLayout(kr)

        # Reiter
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._seite_auftraege(), "Aufträge")
        self.tabs.addTab(self._seite_adapter(), "Adapter")
        self.tabs.addTab(self._seite_test(), "Testbild")
        self.einstellungen = EinstellungenSeite(self.gz)
        self.einstellungen.gespeichert.connect(self._nach_speichern)
        self.tabs.addTab(self.einstellungen, "Einstellungen")
        self.tabs.addTab(self._seite_protokoll(), "Protokoll")
        self.tabs.currentChanged.connect(self._tab_gewechselt)
        lay.addWidget(self.tabs, 1)

        self.statuszeile = dim("")
        lay.addWidget(self.statuszeile)

        self.abfrager = Abfrager(bool(self.gz.get("sensoren", True)))
        self.abfrager.daten.connect(self._daten)
        self.abfrager.start()
        self.log_timer = QTimer(self)
        self.log_timer.timeout.connect(self._log_laden)
        self.log_timer.start(3000)
        if ist_admin():
            self._banner("Die GUI läuft mit Administratorrechten. Den Server bitte nicht als Administrator betreiben – "
                         "GUI als normaler Benutzer starten.")
        if self.gz.get("autostart"):
            QTimer.singleShot(1500, self._autostart)

    # --- Kleinkram
    def _icon(self):
        pm = QtGui.QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor(C["panel"]))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(2, 2, 60, 60, 12, 12)
        p.setBrush(QtGui.QColor(C["rot"]))
        p.drawPolygon(QtGui.QPolygon([QtCore.QPoint(18, 50), QtCore.QPoint(32, 12), QtCore.QPoint(46, 50),
                                      QtCore.QPoint(32, 40)]))
        p.end()
        return QtGui.QIcon(pm)

    def melde(self, text):
        self.statuszeile.setText(f"{time.strftime('%H:%M:%S')}  {text}")

    def _banner(self, text):
        if text:
            self.banner.setText(text)
            self.banner.show()
        else:
            self.banner.hide()

    def _cfg(self):
        return self.letzte.get("cfg") or lies_json(CONFIG_PFAD, {})

    def _adresse(self):
        cfg = self._cfg()
        port = cfg.get("port", 8888)
        if cfg.get("host") == "127.0.0.1":
            return f"http://127.0.0.1:{port}"
        return f"http://{heimnetz_ip() or '127.0.0.1'}:{port}"

    def _adresse_kopieren(self):
        QtWidgets.QApplication.clipboard().setText(self._adresse())
        self.melde(f"Adresse kopiert: {self._adresse()}")

    def _schluessel_kopieren(self):
        key = lies_json(CONFIG_PFAD, {}).get("api_key")
        if key:
            QtWidgets.QApplication.clipboard().setText(key)
            self.melde("API-Schlüssel in die Zwischenablage kopiert.")
        else:
            self.melde("Noch kein API-Schlüssel – er entsteht beim ersten Serverstart.")

    def _autostart(self):
        if not (self.letzte.get("health")):
            self.steuerung.starten()

    def _beenden_fragen(self):
        laufend = [w for w in (self.letzte.get("status") or {}).get("workers", []) if w.get("state") == "busy"]
        if laufend:
            r = QtWidgets.QMessageBox.question(self, "Server beenden",
                                               "Es werden gerade Bilder gerechnet. Trotzdem beenden?\n"
                                               "Offene Aufträge werden beim nächsten Start fortgesetzt.")
            if r != QtWidgets.QMessageBox.Yes:
                return
        self.steuerung.beenden()

    def _nach_speichern(self, neustart):
        self.melde("Einstellungen gespeichert." + (" Server wird neu gestartet ..." if neustart else
                                                   " Wirksam nach dem nächsten Serverstart."))
        if neustart:
            h = self.letzte.get("health")
            if h and not self.steuerung.eigen(h):
                self.melde("Gespeichert. Neustart nicht möglich: Der Server wurde außerhalb der GUI gestartet.")
            elif h:
                self.steuerung.neustart()
            else:
                self.steuerung.starten()

    # --- Daten vom Abfrager
    def _daten(self, d):
        self.letzte.update(d)
        cfg = d.get("cfg") or {}
        h = d.get("health")
        st = d.get("status") or {}
        eigen = self.steuerung.eigen(h)
        busy = self.steuerung.beschaeftigt
        workers = {w.get("gpu_index"): w for w in st.get("workers", [])} if h else {}
        sens = d.get("sensoren", self.letzte.get("sensoren_alt", {}))
        if "sensoren" in d:
            self.letzte["sensoren_alt"] = d["sensoren"]

        if not h:
            text, farbe = ("Startet …" if busy else "Gestoppt"), ("gelb" if busy else "dim")
        elif any(w.get("state") == "busy" for w in workers.values()):
            text, farbe = "Rechnet", "rot_hell"
        elif st.get("loaded"):
            text, farbe = "Bereit", "gruen"
        else:
            text, farbe = "Lädt …", "gelb"
        if h and not eigen:
            text += " (außerhalb der GUI gestartet)"
        self.zustand.setText(text)
        self.punkt.farbe(farbe)
        self.b_start.setEnabled(not h and not busy and not ist_admin())
        self.b_stop.setEnabled(bool(h) and eigen and not busy)
        self.b_neu.setEnabled(bool(h) and eigen and not busy)

        prae = st.get("precision") if h else None
        teile = [self._adresse(), f"Präzision {prae or cfg.get('precision', '–')}"]
        if h:
            teile.append(f"Warteschlange {st.get('queue_length', 0)}")
        self.untertitel.setText("   ·   ".join(teile))

        # Hinweise
        hinweise = []
        if h and not eigen:
            hinweise.append("Dieser Server wurde in einer Konsole gestartet. Die GUI zeigt ihn an, kann ihn aber nicht "
                            "beenden: dort mit Strg+C beenden und dann hier mit „Starten“ neu starten.")
        if h and eigen:
            # Die Worker starten nacheinander, waehrend des Ladens fehlen also Karten in "workers". Neuere Server
            # melden die konfigurierten Karten in "gpus"; bei aelteren nur vergleichen, wenn alle bereit sind.
            if "gpus" in st:
                laufend_gpus = sorted(st["gpus"])
            elif workers and all(w.get("state") in ("ready", "busy") for w in workers.values()) \
                    and len(workers) >= len(cfg.get("gpus", [])):
                laufend_gpus = sorted(w.get("gpu_index") for w in workers.values())
            else:
                laufend_gpus = None
            if (prae and prae != cfg.get("precision")) or (laufend_gpus and laufend_gpus != sorted(cfg.get("gpus", []))):
                hinweise.append("Die gespeicherten Einstellungen weichen vom laufenden Server ab – „Neu starten“, "
                                "damit sie gelten.")
        if ist_admin():
            hinweise.append("Die GUI läuft mit Administratorrechten – bitte als normaler Benutzer starten.")
        self._banner("  ".join(hinweise))

        # Statuszeile: melden, sobald alle Karten bereit sind (nach "Server gestartet ... Karten werden geladen")
        soll = len(st.get("gpus") or cfg.get("gpus") or [])
        bereit_namen = [name for idx, _bus, name in KARTEN
                        if (workers.get(idx) or {}).get("state") in ("ready", "busy")]
        if not h or d.get("status"):  # ohne Status-Antwort nichts folgern
            alle_bereit = bool(h) and soll > 0 and len(bereit_namen) >= soll
            vorher = getattr(self, "_alle_bereit", None)
            if alle_bereit and vorher is False:
                self.melde(f"Server bereit – {', '.join(bereit_namen)} geladen.")
            elif not h and vorher and not busy:
                self.melde("Server nicht mehr erreichbar.")
            self._alle_bereit = alle_bereit

        for idx, w in self.karten.items():
            w.setze(workers.get(idx), sens.get(w.bus), idx in cfg.get("gpus", []))

        if "jobs" in d:
            self._jobs_zeigen(d["jobs"])
        if h and not self.loras and not getattr(self, "_lora_laedt", False):
            self._loras_laden()

    # --- Seite Auftraege
    def _seite_auftraege(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.jobtabelle = QtWidgets.QTableWidget(0, 6)
        self.jobtabelle.setHorizontalHeaderLabels(["Name", "Status", "Fertig", "Fehler", "Gesamt", "Angelegt"])
        self.jobtabelle.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.jobtabelle.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.jobtabelle.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.jobtabelle.verticalHeader().hide()
        lay.addWidget(self.jobtabelle)
        r = QtWidgets.QHBoxLayout()
        r.addWidget(dim("Aufträge (Jobs) überstehen einen Neustart; offene Bilder werden danach fortgesetzt."))
        r.addStretch()
        for text, aktion in (("Abbrechen", "cancel"), ("Fortsetzen", "resume"), ("Aus Liste entfernen", "delete")):
            b = knopf(text)
            b.clicked.connect(lambda _=False, a=aktion: self._job_aktion(a))
            r.addWidget(b)
        lay.addLayout(r)
        return w

    def _jobs_zeigen(self, jobs):
        auswahl = self._job_id()
        self.jobtabelle.setRowCount(len(jobs))
        for i, j in enumerate(jobs):
            c = j.get("counts", {})
            werte = [j.get("name") or "(ohne Namen)", {"done": "fertig", "running": "läuft", "queued": "wartet",
                                                     "error": "mit Fehlern", "cancelled": "abgebrochen"}.get(
                j.get("status"), j.get("status")), str(c.get("done", 0)), str(c.get("error", 0)),
                     str(j.get("total", 0)), time.strftime("%d.%m. %H:%M", time.localtime(j.get("created", 0)))]
            for k, v in enumerate(werte):
                it = QtWidgets.QTableWidgetItem(v)
                it.setData(Qt.UserRole, j.get("job_id"))
                self.jobtabelle.setItem(i, k, it)
            if j.get("job_id") == auswahl:
                self.jobtabelle.selectRow(i)

    def _job_id(self):
        r = self.jobtabelle.currentRow()
        it = self.jobtabelle.item(r, 0) if r >= 0 else None
        return it.data(Qt.UserRole) if it else None

    def _api(self, methode, pfad, **kw):
        cfg = lies_json(CONFIG_PFAD, {})
        return requests.request(methode, f"http://127.0.0.1:{cfg.get('port', 8888)}{pfad}",
                                headers={"Authorization": f"Bearer {cfg.get('api_key', '')}"}, **kw)

    def _job_aktion(self, aktion):
        jid = self._job_id()
        if not jid:
            self.melde("Erst einen Auftrag in der Liste auswählen.")
            return
        if aktion == "delete" and QtWidgets.QMessageBox.question(
                self, "Auftrag entfernen", "Auftrag aus der Liste entfernen? Die Bilder bleiben erhalten.") \
                != QtWidgets.QMessageBox.Yes:
            return
        try:
            if aktion == "delete":
                r = self._api("DELETE", f"/api/jobs/{jid}", timeout=10)
            else:
                r = self._api("POST", f"/api/jobs/{jid}/{aktion}", timeout=10)
            self.melde(f"Auftrag: {aktion} → HTTP {r.status_code}")
        except requests.RequestException as e:
            self.melde(f"Server nicht erreichbar: {e}")
        self.abfrager.jetzt.set()

    # --- Seite Adapter
    def _seite_adapter(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        r = QtWidgets.QHBoxLayout()
        self.suche = QtWidgets.QLineEdit()
        self.suche.setPlaceholderText("Suchen (Teil der id) …")
        self.suche.textChanged.connect(self._loras_zeigen)
        r.addWidget(self.suche, 1)
        self.lora_anzahl = dim("")
        r.addWidget(self.lora_anzahl)
        b = knopf("Neu einlesen")
        b.clicked.connect(self._loras_laden)
        r.addWidget(b)
        b = knopf("id kopieren")
        b.clicked.connect(self._lora_kopieren)
        r.addWidget(b)
        lay.addLayout(r)
        self.loratabelle = QtWidgets.QTableWidget(0, 5)
        self.loratabelle.setHorizontalHeaderLabels(["id", "Format", "Rank", "Größe", "Datei"])
        self.loratabelle.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.loratabelle.horizontalHeader().setSectionResizeMode(4, QtWidgets.QHeaderView.Stretch)
        self.loratabelle.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.loratabelle.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.loratabelle.verticalHeader().hide()
        self.loratabelle.setSortingEnabled(True)
        lay.addWidget(self.loratabelle)
        return w

    def _loras_laden(self):
        self._lora_laedt = True

        def lauf():
            try:
                self.loras = self._api("GET", "/api/models/diffusion-loras", timeout=30).json().get("loras", [])
            except (requests.RequestException, ValueError):
                self.loras = []
            self._lora_laedt = False
            QtCore.QMetaObject.invokeMethod(self, "_loras_fertig", Qt.QueuedConnection)

        threading.Thread(target=lauf, daemon=True).start()

    @QtCore.Slot()
    def _loras_fertig(self):
        self._loras_zeigen()
        aktuell = self.test_lora.currentText()
        self.test_lora.clear()
        self.test_lora.addItem("(ohne LoRA)")
        for l in sorted(self.loras, key=lambda x: x["id"].lower()):
            self.test_lora.addItem(l["id"])
        i = self.test_lora.findText(aktuell)
        if i >= 0:
            self.test_lora.setCurrentIndex(i)

    def _loras_zeigen(self):
        such = self.suche.text().lower().strip()
        liste = [l for l in self.loras if such in l["id"].lower()]
        self.loratabelle.setSortingEnabled(False)
        self.loratabelle.setRowCount(len(liste))
        for i, l in enumerate(liste):
            werte = [l["id"], l.get("format", ""), str(l.get("lora_rank", "")),
                     f"{l.get('size_bytes', 0) / 2**20:.0f} MB", l.get("path", "")]
            for k, v in enumerate(werte):
                self.loratabelle.setItem(i, k, QtWidgets.QTableWidgetItem(v))
        self.loratabelle.setSortingEnabled(True)
        self.lora_anzahl.setText(f"{len(liste)} von {len(self.loras)} Adaptern")

    def _lora_kopieren(self):
        r = self.loratabelle.currentRow()
        if r >= 0:
            lid = self.loratabelle.item(r, 0).text()
            QtWidgets.QApplication.clipboard().setText(lid)
            self.melde(f"id kopiert: {lid}")

    # --- Seite Testbild
    def _seite_test(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        links = QtWidgets.QVBoxLayout()
        f = QtWidgets.QFormLayout()
        self.test_prompt = QtWidgets.QPlainTextEdit(LAUF_PROMPT)
        self.test_prompt.setMinimumHeight(110)
        f.addRow("Prompt", self.test_prompt)
        self.test_lora = QtWidgets.QComboBox()
        self.test_lora.addItem("(ohne LoRA)")
        f.addRow("LoRA", self.test_lora)
        self.test_format = QtWidgets.QComboBox()
        for name, (a, b) in (("1:1 quadratisch", (1, 1)), ("4:3 quer", (4, 3)), ("3:4 hoch", (3, 4)),
                             ("3:2 quer", (3, 2)), ("2:3 hoch", (2, 3)), ("16:9 Breitbild", (16, 9)),
                             ("9:16 hoch", (9, 16)), ("21:9 Kino", (21, 9))):
            self.test_format.addItem(name, (a, b))
        f.addRow("Format", self.test_format)
        self.test_groesse = QtWidgets.QComboBox()
        for s in (16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 2048):
            self.test_groesse.addItem(f"{s} px", s)
        self.test_groesse.setCurrentIndex(self.test_groesse.findData(512))
        f.addRow("Lange Seite", self.test_groesse)
        self.test_masse = QtWidgets.QLabel()
        f.addRow("Bild", self.test_masse)
        self.test_format.currentIndexChanged.connect(self._test_masse_zeigen)
        self.test_groesse.currentIndexChanged.connect(self._test_masse_zeigen)
        self._test_masse_zeigen()
        self.test_seed = QtWidgets.QSpinBox()
        self.test_seed.setRange(0, 2**31 - 1)
        self.test_seed.setValue(11)
        f.addRow("Seed", self.test_seed)
        self.test_steps = QtWidgets.QSpinBox()
        self.test_steps.setRange(1, 100)
        self.test_steps.setValue(20)
        f.addRow("Schritte", self.test_steps)
        self.test_guidance = QtWidgets.QDoubleSpinBox()
        self.test_guidance.setRange(0, 20)
        self.test_guidance.setValue(5.0)
        f.addRow("Guidance", self.test_guidance)
        rr = QtWidgets.QHBoxLayout()
        self.test_ref = QtWidgets.QLineEdit()
        self.test_ref.setPlaceholderText("optional: Referenzbild (FLUX.2-Edit)")
        rr.addWidget(self.test_ref, 1)
        b = knopf("…")
        b.clicked.connect(self._ref_waehlen)
        rr.addWidget(b)
        f.addRow("Referenz", rr)
        self.test_turbo = QtWidgets.QComboBox()
        self.test_turbo.addItem("Aus (Standard, für Vergleichsreihen)", None)
        # benannte Stufen (02.12.2026), nach Qualität geordnet; Zeiten 1024 px, 20 Schritte (MESSWERTE.md 4.5)
        self.test_turbo.addItem("Turbo HD: v7 ohne Quantisierung (~112 s, am nächsten an Gold, bitgleich zu main)", "hd")
        self.test_turbo.addItem("Turbo HD fast: wie HD mit LoRA-Merge + Fusionskerneln (~100 s, gleich nah an Gold)",
                                "hdfast")
        self.test_turbo.addItem("Turbo Quality: 40 % der Schritte fp16, dann W8A8 (~85 s)", "quality")
        self.test_turbo.addItem("Turbo Speed: W8A8 (~68 s)", "speed")
        self.test_turbo.addItem("Turbo Superspeed: W8A8 + int8-Q·Kᵀ (~65 s)", "superspeed")
        self.test_turbo.insertSeparator(self.test_turbo.count())
        self.test_turbo.addItem("Einzeln: int8-Q·Kᵀ (~6 % schneller mit Referenz, leichte Abweichung)", True)
        self.test_turbo.addItem("Einzeln: W8A8 Linear-Schichten (~27 % schneller, deutlichere Abweichung)", "w8a8")
        self.test_turbo.addItem("Einzeln: voll = W8A8 + int8-Q·Kᵀ (~33 % schneller, Ausreißer möglich)", "voll")
        f.addRow("Turbo", self.test_turbo)
        self.test_flash = QtWidgets.QComboBox()
        self.test_flash.addItem("Automatisch (v6; Turbo-Stufen mit v7)", None)
        self.test_flash.addItem("v6 (bisheriger Kernel, für Vergleichsreihen)", "v6")
        self.test_flash.addItem("v7: schnellere Attention (~4–14 % kürzer, Details weichen ab)", "v7")
        f.addRow("Attention", self.test_flash)
        self.test_text = QtWidgets.QComboBox()  # text_kurz (05.12.2026, MESSWERTE.md 4.9)
        self.test_text.addItem("512 Positionen (Standard)", None)
        self.test_text.addItem("256: ~7 % schneller, anderes Bild (wie anderer Seed)", 256)
        self.test_text.addItem("128: ~10 % schneller, deutlicher anderes Bild", 128)
        f.addRow("Text", self.test_text)
        self.test_refcache = QtWidgets.QComboBox()  # ref_cache (05.12.2026, MESSWERTE.md 4.11), nur mit Referenzbild
        self.test_refcache.addItem("Referenz jeden Schritt (Standard)", None)
        self.test_refcache.addItem("Referenz jeden 2. Schritt: ~20 % schneller, kaum sichtbar anders", 2)
        self.test_refcache.addItem("Referenz jeden 4. Schritt: ~32 % schneller, Hintergrund etwas heller", 4)
        f.addRow("Referenz-Cache", self.test_refcache)
        self.test_modell = QtWidgets.QComboBox()
        self.test_modell.addItem("Base (Standard, mit CFG)", None)
        self.test_modell.addItem("Distilled klein-4B (ohne CFG, üblich 4–8 Schritte; Wechsel lädt ~30–60 s)", "klein-4b")
        f.addRow("Modell", self.test_modell)
        links.addLayout(f)
        self.b_test = knopf("Bild erzeugen", primaer=True)
        self.b_test.clicked.connect(self._test_erzeugen)
        links.addWidget(self.b_test)
        self.test_info = dim("")
        self.test_info.setWordWrap(True)
        links.addWidget(self.test_info)
        b = knopf("Ausgabeordner öffnen")
        b.clicked.connect(lambda: os.startfile(lies_json(CONFIG_PFAD, {}).get("output_dir", API_DIR)))
        links.addWidget(b)
        links.addStretch()
        lay.addLayout(links, 2)
        self.test_bild = QtWidgets.QLabel("Noch kein Bild")
        self.test_bild.setAlignment(Qt.AlignCenter)
        self.test_bild.setMinimumSize(420, 420)
        self.test_bild.setStyleSheet(f"background: {C['bg']}; border: 1px solid {C['rand']}; border-radius: 6px;")
        lay.addWidget(self.test_bild, 3)
        return w

    def _ref_waehlen(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Referenzbild", "", "Bilder (*.png *.jpg *.jpeg *.webp)")
        if p:
            self.test_ref.setText(p)

    def _test_masse(self):
        """Breite und Hoehe aus Format und langer Seite, kurze Seite auf ein Vielfaches von 16 gerundet."""
        a, b = self.test_format.currentData()
        lang = self.test_groesse.currentData()
        kurz = max(16, round(lang * min(a, b) / max(a, b) / 16) * 16)
        return (lang, kurz) if a >= b else (kurz, lang)

    def _test_masse_zeigen(self, *_):
        b, h = self._test_masse()
        self.test_masse.setText(f"{b} × {h} px")

    def _test_erzeugen(self):
        if not self.letzte.get("health"):
            self.test_info.setText("Server läuft nicht.")
            return
        breite, hoehe = self._test_masse()
        body = {"prompt": self.test_prompt.toPlainText().strip(), "seed": self.test_seed.value(), "width": breite,
                "height": hoehe, "steps": self.test_steps.value(), "guidance": round(self.test_guidance.value(), 2)}
        if self.test_turbo.currentData() is not None:
            body["turbo"] = self.test_turbo.currentData()
        if self.test_flash.currentData() is not None:
            body["flash"] = self.test_flash.currentData()
        if self.test_text.currentData() is not None:
            body["text_kurz"] = self.test_text.currentData()
        if self.test_refcache.currentData() is not None:
            body["ref_cache"] = self.test_refcache.currentData()
        if self.test_modell.currentData() is not None:
            body["model"] = self.test_modell.currentData()
        if self.test_lora.currentIndex() > 0:
            body["loras"] = [{"id": self.test_lora.currentText(), "weight": 1.0}]
        ref = self.test_ref.text().strip()
        if ref:
            try:
                with open(ref, "rb") as fh:
                    body["init_image"] = "data:image/png;base64," + base64.b64encode(fh.read()).decode()
            except OSError as e:
                self.test_info.setText(f"Referenzbild nicht lesbar: {e}")
                return
        self.b_test.setEnabled(False)
        self.test_info.setText("Wird erzeugt … (512 px ~45 s, 1024 px ~2,5 min, mit Referenz ~5 min, "
                               "2048 px deutlich länger)")
        t0 = time.time()

        def lauf():
            erg = {}
            try:
                r = self._api("POST", "/api/inference/images/generate", json=body, timeout=1800)
                if r.status_code != 200:
                    erg["fehler"] = f"HTTP {r.status_code}: {r.text[:300]}"
                else:
                    b = r.json()["images"][0]
                    cfg = lies_json(CONFIG_PFAD, {})
                    erg["png"] = requests.get(f"http://127.0.0.1:{cfg.get('port', 8888)}{b['url']}", timeout=60).content
                    erg["info"] = f"Fertig nach {dauer(time.time() - t0)} · Seed {b.get('seed')} · {b['url']}"
            except requests.RequestException as e:
                erg["fehler"] = str(e)
            self._test_ergebnis = erg
            QtCore.QMetaObject.invokeMethod(self, "_test_fertig", Qt.QueuedConnection)

        threading.Thread(target=lauf, daemon=True).start()

    @QtCore.Slot()
    def _test_fertig(self):
        erg = getattr(self, "_test_ergebnis", {})
        self.b_test.setEnabled(True)
        if "fehler" in erg:
            self.test_info.setText(f"Fehler: {erg['fehler']}")
            return
        pm = QtGui.QPixmap()
        pm.loadFromData(erg["png"])
        self._test_pixmap = pm
        self._test_skalieren()
        self.test_info.setText(erg["info"])

    def _test_skalieren(self):
        pm = getattr(self, "_test_pixmap", None)
        if pm and not pm.isNull():
            ziel = self.test_bild.size() - QtCore.QSize(8, 8)
            # Pixel-Art: ohne Glaetten skalieren
            self.test_bild.setPixmap(pm.scaled(ziel, Qt.KeepAspectRatio, Qt.FastTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._test_skalieren()

    # --- Seite Protokoll
    def _seite_protokoll(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        r = QtWidgets.QHBoxLayout()
        self.log_wahl = QtWidgets.QComboBox()
        for text, datei in (("Server", "server.log"), ("Worker MI50 #1", "worker0.log"), ("Worker MI50 #2", "worker1.log"),
                            ("Konsole (Startfehler)", "server_konsole.log"),
                            ("Karten: Last ohne Auftrag", "sensoren_auffaellig.log")):
            self.log_wahl.addItem(text, datei)
        self.log_wahl.currentIndexChanged.connect(self._log_laden)
        r.addWidget(self.log_wahl)
        r.addStretch()
        b = knopf("Log-Ordner öffnen")
        b.clicked.connect(lambda: os.startfile(LOG_DIR))
        r.addWidget(b)
        lay.addLayout(r)
        self.log_text = QtWidgets.QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.log_text.setStyleSheet("font-family: Consolas; font-size: 9pt;")
        lay.addWidget(self.log_text)
        return w

    def _tab_gewechselt(self, i):
        if self.tabs.tabText(i) == "Protokoll":
            self._log_laden()
        if self.tabs.tabText(i) == "Einstellungen":
            self.einstellungen.laden()

    def _log_laden(self):
        if self.tabs.tabText(self.tabs.currentIndex()) != "Protokoll":
            return
        pfad = os.path.join(LOG_DIR, self.log_wahl.currentData())
        try:
            with open(pfad, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 120_000))
                text = f.read().decode("utf-8", "replace")
        except OSError:
            text = "(noch kein Log)"
        zeilen = [z for z in text.splitlines() if "it/s]" not in z][-500:]
        sb = self.log_text.verticalScrollBar()
        unten = sb.value() >= sb.maximum() - 4
        self.log_text.setPlainText("\n".join(zeilen))
        if unten:
            sb.setValue(sb.maximum())

    # --- Schliessen
    def closeEvent(self, e):
        h = self.letzte.get("health")
        if h and self.steuerung.eigen(h):
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("GUI schließen")
            box.setText("Der Server läuft. Soll er weiterlaufen?\n"
                        "(Beim nächsten Öffnen übernimmt die GUI ihn wieder.)")
            weiter = box.addButton("Weiterlaufen lassen", QtWidgets.QMessageBox.AcceptRole)
            stop = box.addButton("Server beenden", QtWidgets.QMessageBox.DestructiveRole)
            box.addButton("Abbrechen", QtWidgets.QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() == stop:
                self.steuerung._beenden()
            elif box.clickedButton() != weiter:
                e.ignore()
                return
        self.gz["geometrie"] = bytes(self.saveGeometry().toBase64()).decode()
        self.gz.speichern()
        self.abfrager.stoppen()
        self.abfrager.wait(3000)
        e.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("FLUX MI50 Server")
    app.setStyle("Fusion")
    app.setStyleSheet(STIL)
    try:  # eigenes Taskleisten-Symbol statt dem von Python
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("fluxtrain.server.gui")
    except (OSError, AttributeError):
        pass
    fenster = Hauptfenster()
    fenster.show()
    if "--screenshot" in sys.argv:  # Selbsttest: nach ein paar Sekunden Bild speichern und beenden
        ziel = sys.argv[sys.argv.index("--screenshot") + 1]
        tab = int(sys.argv[sys.argv.index("--tab") + 1]) if "--tab" in sys.argv else 0
        fenster.tabs.setCurrentIndex(tab)

        def bild():
            fenster.grab().save(ziel)
            fenster.abfrager.stoppen()
            fenster.abfrager.wait(3000)
            app.quit()

        QTimer.singleShot(7000, bild)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
