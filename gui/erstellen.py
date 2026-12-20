"""Create and Models tabs of the control GUI (08.12.2026).

Create: one form for every model of the catalogue (api\\modelle.py) - images (FLUX.2 klein 4B/9B, FLUX 3), video
(Wan 2.2), talking avatars (LongCat-Video-Avatar 1.6) and 3D scenes from photos (Grog3D). Jobs go through the API
server (POST /api/jobs), progress and results come back from /api/jobs/{id}; images are shown, videos play in the tab,
3D scenes (GLB) open in a small WebGL viewer (gui\\viewer3d.html, Qt WebEngine).
Models: state of every model, download from Hugging Face with progress (runs without the server), and plain
messages when something is missing (licence not accepted, no login, disk full ...).
"""
import base64
import json
import os
import subprocess
import threading
import time

import requests
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

# Qt WebEngine (3D viewer) must be imported before the QApplication exists; this module is imported before it.
try:
    QtCore.QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    from PySide6 import QtWebEngineCore, QtWebEngineWidgets  # noqa: F401
except Exception:  # noqa: BLE001 - without WebEngine the GLB opens in the browser (download)
    QtWebEngineWidgets = None
VIEWER_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer3d.html")

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_DIR = os.path.join(WURZEL, "api")
PYTHON = os.path.join(WURZEL, "venv-zluda", "Scripts", "python.exe")
HF_CLI = os.path.join(WURZEL, "venv-zluda", "Scripts", "hf.exe")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

STUFEN = [("hd", "HD: closest to full precision"),
          ("hdfast", "HD fast: same quality, about 10 % faster"),
          ("quality", "Quality: first 40 % of steps fp16, then int8"),
          ("speed", "Speed: int8 weights and activations"),
          ("superspeed", "Superspeed: int8 incl. attention, fastest")]
FORMATE = [("1:1 square", (1, 1)), ("4:3 landscape", (4, 3)), ("3:4 portrait", (3, 4)), ("3:2 landscape", (3, 2)),
           ("2:3 portrait", (2, 3)), ("16:9 widescreen", (16, 9)), ("9:16 portrait", (9, 16)), ("21:9 cinema", (21, 9))]
VIDEO_GROESSEN = [("1280 × 704 (720p landscape)", (1280, 704)), ("704 × 1280 (720p portrait)", (704, 1280)),
                  ("960 × 544 (landscape, faster)", (960, 544)), ("544 × 960 (portrait, faster)", (544, 960))]
FLUX2_4B = ("flux2-klein-base-4b", "flux2-klein-4b")


def knopf(text, primaer=False, tip=None):
    b = QtWidgets.QPushButton(text)
    if primaer:
        b.setObjectName("primaer")
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def gb(n):
    return f"{n / 1e9:.1f} GB" if n is not None else "–"


def katalog_lokal():
    """Catalogue without the server: api\\modelle.py status in the venv-zluda Python."""
    r = subprocess.run([PYTHON, os.path.join(API_DIR, "modelle.py"), "status"], capture_output=True, text=True,
                       encoding="utf-8", timeout=120, creationflags=NO_WINDOW)
    return json.loads(r.stdout)


class _Bote(QtCore.QObject):
    """Carries results from worker threads into the GUI thread."""
    signal = Signal(object)


def im_hintergrund(arbeit, fertig):
    bote = _Bote()
    bote.signal.connect(fertig)
    bote.setParent(QtWidgets.QApplication.instance())

    def lauf():
        try:
            erg = arbeit()
        except Exception as e:  # noqa: BLE001 - shown in the GUI
            erg = e
        bote.signal.emit(erg)
        bote.deleteLater()

    threading.Thread(target=lauf, daemon=True).start()


# ------------------------------------------------------------------------------------------------ Models tab
class ModelsSeite(QtWidgets.QWidget):
    katalog_neu = Signal(list)

    def __init__(self, farben, api, server_laeuft):
        super().__init__()
        self.C, self.api, self.server_laeuft = farben, api, server_laeuft
        self.katalog = []
        self.downloads = {}  # id -> {"proc", "done", "total", "state", "message"}
        lay = QtWidgets.QVBoxLayout(self)
        kopf = QtWidgets.QHBoxLayout()
        t = QtWidgets.QLabel("Models")
        t.setStyleSheet("font-size: 12pt; font-weight: 600;")
        kopf.addWidget(t)
        kopf.addStretch()
        b = knopf("Refresh")
        b.clicked.connect(self.aktualisieren)
        kopf.addWidget(b)
        lay.addLayout(kopf)
        self.tabelle = QtWidgets.QTableWidget(0, 6)
        self.tabelle.setHorizontalHeaderLabels(["Model", "Type", "Download", "Licence", "Status", ""])
        self.tabelle.verticalHeader().setVisible(False)
        self.tabelle.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.tabelle.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        h = self.tabelle.horizontalHeader()
        h.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for i in (1, 2, 3, 4, 5):
            h.setSectionResizeMode(i, QtWidgets.QHeaderView.ResizeToContents)
        lay.addWidget(self.tabelle, 1)
        self.meldung = QtWidgets.QLabel("")
        self.meldung.setWordWrap(True)
        self.meldung.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.meldung.setOpenExternalLinks(True)
        lay.addWidget(self.meldung)
        hilfe = QtWidgets.QGroupBox("Hugging Face access")
        hl = QtWidgets.QVBoxLayout(hilfe)
        txt = QtWidgets.QLabel(
            "Downloads go into the Hugging Face cache (or into the folders set as <i>model_paths</i> in "
            "config.json). Some models are <b>gated</b>: open the model page, log in and accept the licence there. "
            "Then log in once on this computer with an access token "
            "(<a href='https://huggingface.co/settings/tokens'>huggingface.co/settings/tokens</a>, type \"Read\").")
        txt.setWordWrap(True)
        txt.setOpenExternalLinks(True)
        hl.addWidget(txt)
        zeile = QtWidgets.QHBoxLayout()
        b = knopf("Log in to Hugging Face …", tip="Opens a terminal with 'hf auth login'.")
        b.clicked.connect(self._login)
        zeile.addWidget(b)
        zeile.addStretch()
        hl.addLayout(zeile)
        lay.addWidget(hilfe)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._zeilen_zeichnen)
        self.timer.start(1000)

    def _login(self):
        if not os.path.exists(HF_CLI):
            self.meldung.setText(f"hf.exe not found in {os.path.dirname(HF_CLI)} (huggingface_hub missing in venv-zluda).")
            return
        subprocess.Popen(["cmd.exe", "/k", HF_CLI, "auth", "login"], creationflags=subprocess.CREATE_NEW_CONSOLE)

    def aktualisieren(self):
        def holen():
            if self.server_laeuft():
                try:
                    r = self.api("GET", "/api/catalog", timeout=60)
                    if r.status_code == 200:
                        return r.json()["models"]
                except requests.RequestException:
                    pass
            return katalog_lokal()

        def fertig(erg):
            if isinstance(erg, Exception):
                self.meldung.setText(f"Could not read the model list: {erg}")
                return
            self.katalog = erg
            self._zeilen_zeichnen()
            self.katalog_neu.emit(erg)

        im_hintergrund(holen, fertig)

    def _zeilen_zeichnen(self):
        if self.tabelle.rowCount() != len(self.katalog):
            self.tabelle.setRowCount(len(self.katalog))
        for i, m in enumerate(self.katalog):
            d = self.downloads.get(m["id"])
            werte = [m["name"], {"image": "Image", "video": "Video", "avatar": "Avatar", "text": "Chat", "3d": "3D",
                                 "audio": "Audio", "music": "Music", "speech": "Speech"}.get(m["task"], m["task"]),
                     f"~{m['download_gb']:.0f} GB" if m.get("download_gb") else "–",
                     ", ".join(sorted({q["license"] + (" · gated" if q["gated"] else "") for q in m["sources"]}))]
            for j, w in enumerate(werte):
                it = self.tabelle.item(i, j)
                if it is None or it.text() != w:
                    it = QtWidgets.QTableWidgetItem(w)
                    if j == 0:
                        it.setToolTip(m["description"])
                    self.tabelle.setItem(i, j, it)
            if d and d["state"] == "running":
                status = f"Downloading {gb(d['done'])} / {gb(d['total'])}" if d.get("total") else "Checking …"
                farbe = self.C["gelb"]
            elif m["ready"]:
                status, farbe = "Ready", self.C["gruen"]
            elif d and d["state"] == "error":
                status, farbe = "Download failed", self.C["rot_hell"]
            else:
                status, farbe = "Not downloaded", self.C["dim"]
            it = self.tabelle.item(i, 4)
            if it is None or it.text() != status:
                it = QtWidgets.QTableWidgetItem(status)
                self.tabelle.setItem(i, 4, it)
            it.setForeground(QtGui.QColor(farbe))
            w = self.tabelle.cellWidget(i, 5)
            soll = "cancel" if d and d["state"] == "running" else ("page" if m["ready"] else "download")
            if w is None or w.property("art") != soll:
                zelle = QtWidgets.QWidget()
                zl = QtWidgets.QHBoxLayout(zelle)
                zl.setContentsMargins(2, 1, 2, 1)
                if soll == "cancel":
                    b = knopf("Cancel")
                    b.clicked.connect(lambda _=False, mid=m["id"]: self._abbrechen(mid))
                elif soll == "download":
                    b = knopf("Download", primaer=True)
                    b.clicked.connect(lambda _=False, mid=m["id"]: self.herunterladen(mid))
                else:
                    b = knopf("Model page")
                    url = m["sources"][0]["url"]
                    b.clicked.connect(lambda _=False, u=url: QtGui.QDesktopServices.openUrl(QtCore.QUrl(u)))
                zl.addWidget(b)
                zelle.setProperty("art", soll)
                self.tabelle.setCellWidget(i, 5, zelle)

    def herunterladen(self, mid):
        if mid in self.downloads and self.downloads[mid]["state"] == "running":
            return
        env = dict(os.environ)
        env.pop("HF_HUB_OFFLINE", None)
        proc = subprocess.Popen([PYTHON, os.path.join(API_DIR, "modelle.py"), "download", mid],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                env=env, creationflags=NO_WINDOW)
        d = {"proc": proc, "done": 0, "total": None, "state": "running", "message": None}
        self.downloads[mid] = d
        name = next((m["name"] for m in self.katalog if m["id"] == mid), mid)
        self.meldung.setText(f"Download of {name} started.")

        def lesen():
            for z in proc.stdout:
                try:
                    ev = json.loads(z)
                except ValueError:
                    continue
                if ev.get("event") in ("start", "progress"):
                    d.update(done=ev.get("done", d["done"]), total=ev.get("total", d["total"]))
                elif ev.get("event") == "done":
                    d.update(state="done", message=ev.get("message"))
                elif ev.get("event") == "error":
                    d.update(state="error", message=ev.get("message"), code=ev.get("code"))
            proc.wait()
            if d["state"] == "running":
                d.update(state="cancelled" if d.get("cancel") else "error",
                         message="Download cancelled." if d.get("cancel") else
                         f"The download process ended unexpectedly (code {proc.returncode}).")
            return d

        def fertig(_):
            if d["state"] == "done":
                self.meldung.setText(f"{name}: download complete.")
            else:
                self.meldung.setText(f"<b>{name}:</b> {d.get('message') or d['state']}")
            self.aktualisieren()

        im_hintergrund(lesen, fertig)

    def _abbrechen(self, mid):
        d = self.downloads.get(mid)
        if d and d["state"] == "running":
            d["cancel"] = True
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(d["proc"].pid)], capture_output=True,
                           creationflags=NO_WINDOW)


# ------------------------------------------------------------------------------------------------ Create tab
class CreateSeite(QtWidgets.QWidget):
    def __init__(self, farben, api, server_laeuft, loras, port, oeffne_modelle, anzahl_karten=lambda: 1):
        super().__init__()
        self.C, self.api, self.server_laeuft, self.loras, self.port = farben, api, server_laeuft, loras, port
        self.oeffne_modelle = oeffne_modelle
        self.anzahl_karten = anzahl_karten  # cards in config.json "gpus" (two-card jobs need 2)
        self.katalog = []
        self.job = None
        self.ergebnis_pfad = None
        lay = QtWidgets.QHBoxLayout(self)
        links_w = QtWidgets.QWidget()
        links = QtWidgets.QVBoxLayout(links_w)
        links.setContentsMargins(0, 0, 0, 0)
        f = QtWidgets.QFormLayout()
        self.form = f
        self.modell = QtWidgets.QComboBox()
        self.modell.currentIndexChanged.connect(self._modell_gewechselt)
        f.addRow("Model", self.modell)
        self.beschreibung = QtWidgets.QLabel("")
        self.beschreibung.setWordWrap(True)
        self.beschreibung.setStyleSheet(f"color: {self.C['dim']};")
        f.addRow("", self.beschreibung)
        self.prompt = QtWidgets.QPlainTextEdit()
        self.prompt.setPlaceholderText("Describe the image, video or sound …")
        self.prompt.setMinimumHeight(90)
        f.addRow("Prompt", self.prompt)
        self.negativ = QtWidgets.QLineEdit()
        self.negativ.setPlaceholderText("optional")
        f.addRow("Negative prompt", self.negativ)
        # image size
        self.format = QtWidgets.QComboBox()
        for name, ab in FORMATE:
            self.format.addItem(name, ab)
        self.groesse = QtWidgets.QComboBox()
        for s in (512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 2048):
            self.groesse.addItem(f"{s} px", s)
        self.groesse.setCurrentIndex(self.groesse.findData(1024))
        self.masse = QtWidgets.QLabel()
        self.format.currentIndexChanged.connect(self._masse_zeigen)
        self.groesse.currentIndexChanged.connect(self._masse_zeigen)
        f.addRow("Format", self.format)
        f.addRow("Long side", self.groesse)
        f.addRow("Image", self.masse)
        # video
        self.video_groesse = QtWidgets.QComboBox()
        for name, wh in VIDEO_GROESSEN:
            self.video_groesse.addItem(name, wh)
        f.addRow("Resolution", self.video_groesse)
        self.dauer = QtWidgets.QDoubleSpinBox()
        self.dauer.setRange(0.2, 5.0)
        self.dauer.setSingleStep(0.2)
        self.dauer.setValue(1.4)
        self.dauer.setSuffix(" s")
        self.dauer.valueChanged.connect(self._frames_zeigen)
        self.frames_info = QtWidgets.QLabel()
        f.addRow("Duration", self.dauer)
        f.addRow("Frames", self.frames_info)
        self.startbild = self._datei_zeile("optional: start image (image-to-video; scaled and cropped to the size)",
                                           "Images (*.png *.jpg *.jpeg *.webp)")
        f.addRow("Start image", self.startbild)
        # avatar
        self.foto = self._datei_zeile("Photo of the person (PNG/JPG)", "Images (*.png *.jpg *.jpeg *.webp)")
        f.addRow("Photo", self.foto)
        self.audio = self._datei_zeile("Audio clip with speech or singing (WAV/MP3/FLAC/OGG/M4A)",
                                       "Audio (*.wav *.mp3 *.flac *.ogg *.m4a)")
        f.addRow("Audio", self.audio)
        self.max_s = QtWidgets.QSpinBox()
        self.max_s.setRange(0, 600)
        self.max_s.setSuffix(" s")
        self.max_s.setSpecialValueText("whole clip")
        f.addRow("Max. length", self.max_s)
        # 3D (Grog3D): 1-16 photos of the same scene, optional texture
        fw = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(fw)
        fv.setContentsMargins(0, 0, 0, 0)
        self.fotos3d = QtWidgets.QListWidget()
        self.fotos3d.setMaximumHeight(110)
        self.fotos3d.setToolTip("Photos of the same room or object from different viewpoints (1-16). The first photo "
                                "sets the start view of the result.")
        fv.addWidget(self.fotos3d)
        fh = QtWidgets.QHBoxLayout()
        b = knopf("Add photos …")
        b.clicked.connect(self._fotos_waehlen)
        fh.addWidget(b)
        b = knopf("Clear")
        b.clicked.connect(self.fotos3d.clear)
        fh.addWidget(b)
        fh.addStretch()
        fv.addLayout(fh)
        self.fotos3d_zeile = fw
        f.addRow("Photos", fw)
        self.textur3d = QtWidgets.QCheckBox("Texture (PBR, about 4 min more)")
        self.textur3d.setToolTip("Without: grey mesh (repaired). With: texture flow and bake to a 2048² PBR texture.")
        f.addRow("Texture", self.textur3d)
        # FLiTo: one image; optional 3D Gaussians as .ply next to the GLB
        self.gauss3d = QtWidgets.QCheckBox("Also save the 3D Gaussians (.ply, about 200 MB)")
        f.addRow("Gaussians", self.gauss3d)
        self.pbr3d = QtWidgets.QComboBox()
        for text, wert in (("Vertex colours (SDF mesh)", "sdf"), ("Vertex colours + metallic/roughness", "sdf_pbr"),
                           ("PBR mesh (Apple's preview)", "pbr")):
            self.pbr3d.addItem(text, wert)
        self.pbr3d.setToolTip("Vertex colours: the detailed mesh coloured from the Gaussians. + metallic/roughness: the "
                              "same mesh and colours with PBR values per vertex from the PBR decoder (about 25 s more; "
                              "custom attributes _METALLIC/_ROUGHNESS, not shown by most viewers). PBR mesh: Apple's "
                              "preview, 1 million faces, less colour detail, complex geometry can become triangle soup.")
        f.addRow("Mesh", self.pbr3d)
        # TRELLIS.2: resolution of the shape, face count and texture size of the GLB
        self.aufl3d = QtWidgets.QComboBox()
        for text, wert in (("512 (about 2 min)", 512), ("1024 (5 to 20 min)", 1024)):
            self.aufl3d.addItem(text, wert)
        self.aufl3d.setToolTip("Voxel resolution the model works at. 512 is enough for most objects; 1024 mainly gives "
                               "finer surface texture and takes far longer. The job after a 1024 job loads the models "
                               "again.")
        f.addRow("Resolution", self.aufl3d)
        self.faces3d = QtWidgets.QSpinBox()
        self.faces3d.setRange(1000, 2000000)
        self.faces3d.setSingleStep(10000)
        self.faces3d.setGroupSeparatorShown(True)
        self.faces3d.setValue(500000)
        self.faces3d.setToolTip("Target number of triangles of the finished mesh. 50,000 keeps the shape well and is a "
                                "good choice for games, 20,000 for small or distant objects; below 10,000 complex "
                                "objects fall apart.")
        f.addRow("Faces", self.faces3d)
        self.texgr3d = QtWidgets.QComboBox()
        for wert in (1024, 2048, 4096):
            self.texgr3d.addItem(f"{wert} × {wert}", wert)
        self.texgr3d.setCurrentIndex(1)
        f.addRow("Texture size", self.texgr3d)
        # audio (MOSS-SoundEffect): length of the sound
        self.laenge_audio = QtWidgets.QDoubleSpinBox()
        self.laenge_audio.setRange(0.1, 30.0)
        self.laenge_audio.setSingleStep(0.5)
        self.laenge_audio.setDecimals(1)
        self.laenge_audio.setValue(5.0)
        self.laenge_audio.setSuffix(" s")
        self.laenge_audio.setToolTip("Length of the sound (48 kHz mono WAV). The time per clip hardly depends on it: "
                                     "the model always computes a 30 s window.")
        f.addRow("Length", self.laenge_audio)
        # music (ACE-Step): lyrics, language, length, optional tempo/key/metre, planner
        self.lyrics = QtWidgets.QPlainTextEdit()
        self.lyrics.setPlaceholderText("Lyrics with section tags, e.g.\n[Verse]\n…\n[Chorus]\n…\n\nEmpty = instrumental")
        self.lyrics.setMinimumHeight(110)
        f.addRow("Lyrics", self.lyrics)
        self.sprache = QtWidgets.QComboBox()
        self.sprache.setEditable(True)
        for code in ("unknown", "en", "de", "ja", "zh", "ko", "es", "fr", "it", "pt", "ru"):
            self.sprache.addItem(code)
        self.sprache.setToolTip("Language of the lyrics (code). 'unknown' lets the model decide.")
        f.addRow("Language", self.sprache)
        self.laenge_musik = QtWidgets.QSpinBox()
        self.laenge_musik.setRange(10, 300)
        self.laenge_musik.setSingleStep(10)
        self.laenge_musik.setValue(60)
        self.laenge_musik.setSuffix(" s")
        f.addRow("Length", self.laenge_musik)
        self.bpm = QtWidgets.QSpinBox()
        self.bpm.setRange(0, 300)
        self.bpm.setSpecialValueText("auto")
        f.addRow("Tempo (BPM)", self.bpm)
        self.tonart = QtWidgets.QLineEdit()
        self.tonart.setPlaceholderText("auto, e.g. C major or F# minor")
        f.addRow("Key", self.tonart)
        self.takt = QtWidgets.QComboBox()
        for text, wert in (("auto", None), ("4/4", "4"), ("3/4", "3"), ("6/8", "6"), ("2/4", "2")):
            self.takt.addItem(text, wert)
        f.addRow("Metre", self.takt)
        self.variante = QtWidgets.QComboBox()
        self.variante.addItem("XL-turbo 4B (best)", "xl-turbo")
        self.variante.addItem("turbo 2B (a few seconds faster)", "turbo")
        self.variante.setToolTip("Size of the diffusion model. Both stay loaded once used; the planner takes most of "
                                 "the time either way.")
        f.addRow("Model size", self.variante)
        # speech (Qwen3-TTS): mode, voice description / preset speaker / reference WAV, language
        self.tts_modus = QtWidgets.QComboBox()
        for text, wert in (("Design a voice from a description", "design"), ("Preset voice", "preset"),
                           ("Clone a voice from a WAV", "clone")):
            self.tts_modus.addItem(text, wert)
        self.tts_modus.setToolTip("For a character that speaks many lines: design a voice once, keep a good result "
                                  "as reference WAV, then clone it for every further line.")
        self.tts_modus.currentIndexChanged.connect(lambda *_: self._sichtbarkeit(self._m()))
        f.addRow("Voice", self.tts_modus)
        self.stimme = QtWidgets.QLineEdit()
        self.stimme.setPlaceholderText("e.g. an old, cackling witch with a high, scratchy voice")
        f.addRow("Description", self.stimme)
        self.sprecher = QtWidgets.QComboBox()
        for sp in ("serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan"):
            self.sprecher.addItem(sp)
        f.addRow("Speaker", self.sprecher)
        self.anweisung = QtWidgets.QLineEdit()
        self.anweisung.setPlaceholderText("optional style, e.g. speak calmly and a little mysterious")
        f.addRow("Style", self.anweisung)
        self.ref_wav = self._datei_zeile("Reference voice (WAV, 3-15 s, clean speech)", "WAV (*.wav)")
        f.addRow("Reference", self.ref_wav)
        self.ref_text = QtWidgets.QLineEdit()
        self.ref_text.setPlaceholderText("optional: exact words spoken in the reference (better similarity)")
        f.addRow("Ref. text", self.ref_text)
        self.tts_sprache = QtWidgets.QComboBox()
        for code in ("auto", "english", "german", "french", "spanish", "italian", "portuguese", "russian", "japanese",
                     "korean", "chinese"):
            self.tts_sprache.addItem(code)
        f.addRow("Speech language", self.tts_sprache)
        self.planer = QtWidgets.QCheckBox("Planner (recommended)")
        self.planer.setChecked(True)
        self.planer.setToolTip("A 1.7B language model first writes the arrangement and plans the structure (about "
                               "30-50 s). Without it the result sounds clearly weaker.")
        f.addRow("Planner", self.planer)
        self.normal_audio = QtWidgets.QCheckBox("Normalize (peak −1 dBFS)")
        self.normal_audio.setToolTip("The model's levels vary a lot (a door creak can peak at 2 %, a sword hit at "
                                     "100 %). Ticked: the clip is scaled so its peak sits at −1 dBFS.")
        f.addRow("Level", self.normal_audio)
        # video and avatar: both cards (Wan: CFG split, LongCat: context parallel)
        self.zwei = QtWidgets.QCheckBox("Use both cards")
        f.addRow("Cards", self.zwei)
        # FLUX.2 4B extras
        self.lora = QtWidgets.QComboBox()
        f.addRow("LoRA", self.lora)
        self.referenz = self._datei_zeile("optional: reference image (edit)", "Images (*.png *.jpg *.jpeg *.webp)")
        f.addRow("Reference", self.referenz)
        # common
        self.stufe = QtWidgets.QComboBox()
        f.addRow("Stage", self.stufe)
        self.schritte = QtWidgets.QSpinBox()
        self.schritte.setRange(1, 100)
        f.addRow("Steps", self.schritte)
        self.guidance = QtWidgets.QDoubleSpinBox()
        self.guidance.setRange(0, 20)
        self.guidance.setSingleStep(0.5)
        f.addRow("Guidance", self.guidance)
        sz = QtWidgets.QHBoxLayout()
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(11)
        sz.addWidget(self.seed, 1)
        b = knopf("Random")
        b.clicked.connect(lambda: self.seed.setValue(int.from_bytes(os.urandom(4), "little") % (2**31)))
        sz.addWidget(b)
        f.addRow("Seed", sz)
        links.addLayout(f)
        knoepfe = QtWidgets.QHBoxLayout()
        self.b_los = knopf("Generate", primaer=True)
        self.b_los.clicked.connect(self._erzeugen)
        knoepfe.addWidget(self.b_los, 1)
        self.b_stop = knopf("Cancel")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._abbrechen)
        knoepfe.addWidget(self.b_stop)
        links.addLayout(knoepfe)
        self.fortschritt = QtWidgets.QProgressBar()
        self.fortschritt.setRange(0, 1)
        self.fortschritt.setValue(0)
        self.fortschritt.setTextVisible(True)
        links.addWidget(self.fortschritt)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextBrowserInteraction)
        links.addWidget(self.info)
        b = knopf("Open output folder")
        b.clicked.connect(self._ordner)
        links.addWidget(b)
        links.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        links_w.setMinimumWidth(440)
        scroll.setMinimumWidth(460)
        scroll.setWidget(links_w)
        lay.addWidget(scroll, 2)
        # result area: image or video
        rechts = QtWidgets.QVBoxLayout()
        self.stapel = QtWidgets.QStackedWidget()
        self.bild = QtWidgets.QLabel("No result yet")
        self.bild.setAlignment(Qt.AlignCenter)
        self.bild.setMinimumSize(420, 420)
        self.bild.setStyleSheet(f"background: {self.C['bg']}; border: 1px solid {self.C['rand']}; border-radius: 6px;")
        self.stapel.addWidget(self.bild)
        self.player = None
        self.video_widget = None
        self.viewer3d = None   # Qt WebEngine view, created on the first 3D result
        try:
            from PySide6 import QtMultimedia, QtMultimediaWidgets
            self.video_widget = QtMultimediaWidgets.QVideoWidget()
            self.player = QtMultimedia.QMediaPlayer(self)
            self.audio_out = QtMultimedia.QAudioOutput(self)
            self.player.setAudioOutput(self.audio_out)
            self.player.setVideoOutput(self.video_widget)
            self.player.setLoops(QtMultimedia.QMediaPlayer.Infinite)
            self.stapel.addWidget(self.video_widget)
        except Exception:  # noqa: BLE001 - without Qt Multimedia the video opens in the system player
            self.player = None
        rechts.addWidget(self.stapel, 1)
        vz = QtWidgets.QHBoxLayout()
        self.b_play = knopf("Play / pause")
        self.b_play.clicked.connect(self._play)
        self.b_extern = knopf("Open file")
        self.b_extern.clicked.connect(self._extern)
        vz.addWidget(self.b_play)
        vz.addWidget(self.b_extern)
        vz.addStretch()
        rechts.addLayout(vz)
        lay.addLayout(rechts, 3)
        self.pixmap = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._abfragen)
        self._masse_zeigen()
        self._frames_zeigen()
        self._sichtbarkeit(None)

    # --- form helpers
    def _datei_zeile(self, platzhalter, filter_):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        e = QtWidgets.QLineEdit()
        e.setPlaceholderText(platzhalter)
        h.addWidget(e, 1)
        b = knopf("…")
        b.clicked.connect(lambda: self._waehlen(e, filter_))
        h.addWidget(b)
        w.feld = e
        return w

    def _waehlen(self, feld, filter_):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose file", "", filter_)
        if p:
            feld.setText(p)

    def _masse(self):
        a, b = self.format.currentData()
        lang = self.groesse.currentData()
        kurz = max(16, round(lang * min(a, b) / max(a, b) / 16) * 16)
        return (lang, kurz) if a >= b else (kurz, lang)

    def _masse_zeigen(self, *_):
        b, h = self._masse()
        self.masse.setText(f"{b} × {h} px")

    def _frames(self):
        return int(round(self.dauer.value() * 24 / 4)) * 4 + 1

    def _frames_zeigen(self, *_):
        self.frames_info.setText(f"{self._frames()} frames at 24 fps")

    def _zeile(self, feld, sichtbar):
        self.form.setRowVisible(feld, sichtbar)

    def _fotos_waehlen(self):
        pfade, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Choose photos", "",
                                                          "Images (*.png *.jpg *.jpeg *.webp)")
        for pf in pfade:
            if self.fotos3d.count() < 16:
                self.fotos3d.addItem(pf)

    def _sichtbarkeit(self, m):
        art = m["task"] if m else "image"
        flito = bool(m) and m["id"] == "flito"
        trellis = bool(m) and m["id"] == "trellis2"
        self._zeile(self.fotos3d_zeile, art == "3d")
        self._zeile(self.textur3d, art == "3d" and not flito and not trellis)
        self._zeile(self.gauss3d, art == "3d" and flito)
        self._zeile(self.pbr3d, art == "3d" and flito)
        for feld in (self.aufl3d, self.faces3d, self.texgr3d):
            self._zeile(feld, art == "3d" and trellis)
        self.fotos3d.setToolTip("FLiTo: one image of the object (the first in the list), frontal, best on a plain green "
                                "background or as PNG with transparency. Research use only (Apple licence)." if flito else
                                "TRELLIS.2: one image of the object (the first in the list), best on a plain green "
                                "background or as PNG with transparency." if trellis else
                                "Photos of the same room or object from different viewpoints (1-16). The first photo "
                                "sets the start view of the result.")
        self._zeile(self.prompt, art != "3d")
        self._zeile(self.stufe, art != "3d")
        fl4 = bool(m) and m["id"] in FLUX2_4B
        for feld in (self.format, self.groesse, self.masse):
            self._zeile(feld, art == "image")
        for feld in (self.video_groesse, self.dauer, self.frames_info, self.startbild):
            self._zeile(feld, art == "video")
        self._zeile(self.zwei, art in ("video", "avatar"))
        try:
            n = int(self.anzahl_karten())
        except Exception:  # noqa: BLE001
            n = 1
        self.zwei.setEnabled(n >= 2)
        self.zwei.setToolTip(
            ("Wan: the second card computes the unconditional (CFG) pass at the same time, about 2x faster, same "
             "result. Needs guidance above 1." if art == "video" else
             "LongCat: both cards share every step (context parallel), about 1.8x faster.")
            + ("" if n >= 2 else "\nOnly one card is set up in Settings - tick both cards there and restart the "
                                 "server.")
            + "\nWhile the job runs, the other card's worker lends its card and takes no jobs.")
        if n < 2:
            self.zwei.setChecked(False)
        for feld in (self.foto, self.audio, self.max_s):
            self._zeile(feld, art == "avatar")
        self._zeile(self.laenge_audio, art == "audio")
        self._zeile(self.normal_audio, art in ("audio", "music", "speech"))
        tm = self.tts_modus.currentData() if hasattr(self, "tts_modus") else "design"
        self._zeile(self.tts_modus, art == "speech")
        self._zeile(self.tts_sprache, art == "speech")
        self._zeile(self.stimme, art == "speech" and tm == "design")
        self._zeile(self.sprecher, art == "speech" and tm == "preset")
        self._zeile(self.anweisung, art == "speech" and tm == "preset")
        self._zeile(self.ref_wav, art == "speech" and tm == "clone")
        self._zeile(self.ref_text, art == "speech" and tm == "clone")
        for feld in (self.lyrics, self.sprache, self.laenge_musik, self.bpm, self.tonart, self.takt, self.variante,
                     self.planer):
            self._zeile(feld, art == "music")
        self._zeile(self.negativ, art in ("video", "audio") or (m is not None and m["id"] == "flux2-klein-base-4b"))
        self._zeile(self.lora, fl4)
        self._zeile(self.referenz, art == "image" and m is not None and bool(m.get("references")))
        self._zeile(self.schritte, art not in ("avatar", "3d", "music", "speech"))
        self._zeile(self.guidance, art not in ("avatar", "3d", "music", "speech") and
                    (m is None or m["default_guidance"] != 1.0))
        if art == "music":
            self.normal_audio.setChecked(True)

    def katalog_setzen(self, katalog):
        aktuell = self.modell.currentData()
        self.katalog = katalog
        self.modell.blockSignals(True)
        self.modell.clear()
        for m in katalog:
            if m["task"] == "text":  # chat models (FLUNG) run through /v1/chat/completions, not this form
                continue
            self.modell.addItem(m["name"] + ("" if m["ready"] else "  (not downloaded)"), m["id"])
        i = self.modell.findData(aktuell) if aktuell else 0
        self.modell.setCurrentIndex(max(0, i))
        self.modell.blockSignals(False)
        self._modell_gewechselt()

    def loras_setzen(self, namen):
        aktuell = self.lora.currentText()
        self.lora.clear()
        self.lora.addItem("(no LoRA)")
        for n in namen:
            self.lora.addItem(n)
        i = self.lora.findText(aktuell)
        if i >= 0:
            self.lora.setCurrentIndex(i)

    def _m(self):
        mid = self.modell.currentData()
        return next((m for m in self.katalog if m["id"] == mid), None)

    def _modell_gewechselt(self, *_):
        m = self._m()
        self._sichtbarkeit(m)
        if not m:
            return
        hinweis = "" if m["ready"] else "  <b>Not downloaded yet</b> – see the Models tab."
        self.beschreibung.setText(m["description"] + hinweis)
        self.schritte.setValue(m["default_steps"])
        self.guidance.setValue(m["default_guidance"])
        self.stufe.clear()
        nur = {"avatar": ("speed", "superspeed"), "audio": ("hd", "speed"), "music": ("speed",),
               "speech": ("speed",)}.get(m["task"])
        erlaubt = [s for s in STUFEN if nur is None or s[0] in nur]
        for wert, text in erlaubt:
            self.stufe.addItem(text, wert)
        standard = "superspeed" if m["task"] == "avatar" else ("hd" if m["id"] in FLUX2_4B else "speed")
        self.stufe.setCurrentIndex(max(0, self.stufe.findData(standard)))

    # --- run
    def _b64(self, pfad, art):
        with open(pfad, "rb") as fh:
            roh = fh.read()
        return f"data:{art};base64," + base64.b64encode(roh).decode()

    def _erzeugen(self):
        m = self._m()
        if not m:
            self.info.setText("The model list is empty – is the server running?")
            return
        if not self.server_laeuft():
            self.info.setText("The server is not running. Start it at the top of the window.")
            return
        if not m["ready"]:
            self.info.setText(f"{m['name']} is not downloaded yet.")
            self.oeffne_modelle()
            return
        body = {"prompt": self.prompt.toPlainText().strip(), "seed": self.seed.value(), "turbo": self.stufe.currentData()}
        if m["id"] in FLUX2_4B:
            body["model"] = "klein-4b" if m["id"] == "flux2-klein-4b" else "klein-base-4b"
        else:
            body["model"] = m["id"]
        try:
            if m["task"] == "image":
                body["width"], body["height"] = self._masse()
                body.update(steps=self.schritte.value(), guidance=round(self.guidance.value(), 2))
                if m.get("references") and self.referenz.feld.text().strip():
                    body["init_image"] = self._b64(self.referenz.feld.text().strip(), "image/png")
                if m["id"] in FLUX2_4B:
                    if self.lora.currentIndex() > 0:
                        body["loras"] = [{"id": self.lora.currentText(), "weight": 1.0}]
                    if self.negativ.text().strip() and m["id"] == "flux2-klein-base-4b":
                        body["negative_prompt"] = self.negativ.text().strip()
            elif m["task"] == "video":
                body["width"], body["height"] = self.video_groesse.currentData()
                body.update(frames=self._frames(), steps=self.schritte.value(), guidance=round(self.guidance.value(), 2))
                if self.negativ.text().strip():
                    body["negative_prompt"] = self.negativ.text().strip()
                if self.startbild.feld.text().strip():
                    body["init_image"] = self._b64(self.startbild.feld.text().strip(), "image/png")
            elif m["task"] == "3d":
                fotos = [self.fotos3d.item(i).text() for i in range(self.fotos3d.count())]
                if not fotos:
                    self.info.setText("Add a photo or image first (Add photos …).")
                    return
                body["turbo"] = "standard"
                if m["id"] == "flito":   # one image; research use only (Apple licence)
                    body["init_image"] = self._b64(fotos[0], "image/png")
                    body["gaussians"] = self.gauss3d.isChecked()
                    body["mesh"] = self.pbr3d.currentData()
                elif m["id"] == "trellis2":   # one image
                    body["init_image"] = self._b64(fotos[0], "image/png")
                    body.update(resolution=self.aufl3d.currentData(), faces=self.faces3d.value(),
                                texture_size=self.texgr3d.currentData())
                else:
                    body["reference_images"] = [self._b64(pf, "image/png") for pf in fotos]
                    body["texture"] = self.textur3d.isChecked()
            elif m["task"] == "speech":
                tm = self.tts_modus.currentData()
                body.update(mode=tm, language=self.tts_sprache.currentText(), normalize=self.normal_audio.isChecked())
                if tm == "design":
                    if not self.stimme.text().strip():
                        self.info.setText("Describe the voice (Description), e.g. 'a deep, calm old man'.")
                        return
                    body["voice"] = self.stimme.text().strip()
                elif tm == "preset":
                    body["speaker"] = self.sprecher.currentText()
                    if self.anweisung.text().strip():
                        body["instruct"] = self.anweisung.text().strip()
                else:
                    if not self.ref_wav.feld.text().strip():
                        self.info.setText("Choose a reference WAV for cloning.")
                        return
                    body["ref_audio"] = self._b64(self.ref_wav.feld.text().strip(), "audio/wav")
                    if self.ref_text.text().strip():
                        body["ref_text"] = self.ref_text.text().strip()
            elif m["task"] == "music":
                body.update(seconds=self.laenge_musik.value(), lyrics=self.lyrics.toPlainText().strip(),
                            language=self.sprache.currentText().strip() or "unknown",
                            planner=self.planer.isChecked(), normalize=self.normal_audio.isChecked(),
                            variant=self.variante.currentData())
                if self.bpm.value():
                    body["bpm"] = self.bpm.value()
                if self.tonart.text().strip():
                    body["key"] = self.tonart.text().strip()
                if self.takt.currentData():
                    body["time_signature"] = self.takt.currentData()
            elif m["task"] == "audio":
                body.update(seconds=round(self.laenge_audio.value(), 1), steps=self.schritte.value(),
                            guidance=round(self.guidance.value(), 2), normalize=self.normal_audio.isChecked())
                if self.negativ.text().strip():
                    body["negative_prompt"] = self.negativ.text().strip()
            else:
                if not self.foto.feld.text().strip() or not self.audio.feld.text().strip():
                    self.info.setText("The avatar needs a photo and an audio clip.")
                    return
                body["init_image"] = self._b64(self.foto.feld.text().strip(), "image/png")
                body["audio"] = self._b64(self.audio.feld.text().strip(), "audio/mpeg")
                if self.max_s.value():
                    body["max_seconds"] = self.max_s.value()
            if m["task"] in ("video", "avatar") and self.zwei.isEnabled() and self.zwei.isChecked():
                body["cards"] = 2
        except OSError as e:
            self.info.setText(f"File not readable: {e}")
            return
        if not body["prompt"] and m["task"] not in ("avatar", "3d"):
            self.info.setText("Please enter a prompt.")
            return
        self.b_los.setEnabled(False)
        self.info.setText("Sending …")

        def senden():
            r = self.api("POST", "/api/jobs", json={"items": [body], "name": f"GUI {m['name']}",
                                                    "skip_existing": False}, timeout=120)
            if r.status_code != 200:
                try:
                    return RuntimeError(r.json().get("detail", r.text))
                except ValueError:
                    return RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json()

        def fertig(erg):
            if isinstance(erg, Exception):
                self.b_los.setEnabled(True)
                self.info.setText(f"<b>Not started:</b> {erg}")
                return
            self.job = {"id": erg["job_id"], "start": time.time(), "kind": m["task"]}
            self.b_stop.setEnabled(True)
            self.fortschritt.setRange(0, 0)
            self.info.setText("Queued …")
            self.timer.start(2000)

        im_hintergrund(senden, fertig)

    def _abbrechen(self):
        if not self.job:
            return
        jid = self.job["id"]
        im_hintergrund(lambda: self.api("POST", f"/api/jobs/{jid}/cancel", timeout=30), lambda _: None)
        self.info.setText("Cancelling …")

    def _abfragen(self):
        if not self.job or getattr(self, "_fragt", False):
            return
        self._fragt = True
        jid = self.job["id"]

        def holen():
            return self.api("GET", f"/api/jobs/{jid}", timeout=30).json()

        def fertig(erg):
            self._fragt = False
            if isinstance(erg, Exception) or not self.job:
                return
            t = (erg.get("tasks") or [{}])[0]
            lauf = time.time() - self.job["start"]
            p = t.get("progress") or {}
            phase = {"plan": "planner: writing the arrangement", "codes": "planner: composing",
                     "text": "encoding the prompt", "audio": "reading the audio", "load": "loading the model",
                     "image": "encoding the start image",
                     "model": "loading the model", "prepare": "preparing", "denoise": "denoising",
                     "decode": "decoding", "section": "video sections", "queued": "waiting for a card"}.get(
                p.get("phase"), p.get("phase") or "")
            if t.get("status") in ("queued", "running"):
                if p.get("total"):
                    self.fortschritt.setRange(0, int(p["total"]))
                    self.fortschritt.setValue(int(p.get("step") or 0))
                schritt = (f"{100 * (p.get('step') or 0) / p['total']:.0f} %" if self.job.get("kind") == "3d" and p.get("total")
                           else f"{p.get('step', '')}/{p.get('total', '')}")
                self.info.setText(f"{'Running' if t.get('status') == 'running' else 'Queued'} · {phase} "
                                  f"{schritt} · {int(lauf // 60)} min {int(lauf % 60):02d} s")
                return
            self.timer.stop()
            self.b_los.setEnabled(True)
            self.b_stop.setEnabled(False)
            self.fortschritt.setRange(0, 1)
            self.fortschritt.setValue(1 if t.get("status") == "done" else 0)
            if t.get("status") != "done":
                self.info.setText(f"<b>{t.get('status', 'error').capitalize()}:</b> {t.get('error') or ''}")
                self.job = None
                return
            self._zeigen(t["image"], lauf)
            self.job = None

        im_hintergrund(holen, fertig)

    def _url(self, pfad):
        return f"http://127.0.0.1:{self.port()}{pfad}"

    def _zeigen(self, b, lauf):
        meta = b.get("metadata") or {}
        text = f"Done after {int(lauf // 60)} min {int(lauf % 60):02d} s · seed {b.get('seed')}"
        if meta.get("video_seconds") or meta.get("frames"):
            text += f" · {meta.get('frames')} frames"
        if b.get("kind") == "3d":
            text += f" · {meta.get('views')} photos · {meta.get('faces') or '?'} faces" + \
                    (" · textured" if meta.get("texture") else "") + \
                    (" · research use only" if meta.get("model_version") == "flito" else "")
        if b.get("kind") in ("audio", "music", "speech"):
            text += f" · {meta.get('seconds')} s, {(meta.get('sample_rate') or 48000) // 1000} kHz WAV"
        if b.get("kind") == "music" and (meta.get("metas") or {}).get("bpm"):
            ms = meta["metas"]
            text += f" · {ms.get('bpm')} BPM" + (f", {ms.get('keyscale')}" if ms.get("keyscale") else "")
        self.info.setText(text)
        self.ergebnis_url = self._url(b["url"])
        self.b_play.setVisible(b.get("kind") in ("video", "avatar", "audio", "music", "speech"))   # play/pause for videos and sounds
        if b.get("kind") == "3d":
            # which way is up in the GLB: Grog3D camera frame (y down), TRELLIS.2 glTF standard (y up), FLiTo z up
            self._zeige_3d(self.ergebnis_url, {"trellis2": "y", "flito": "z"}.get(meta.get("model_version"), "kamera"))
        elif b.get("kind") in ("audio", "music", "speech"):
            self.pixmap = None
            self.bild.setPixmap(QtGui.QPixmap())
            self.bild.setText(f"♪  {b.get('prompt') or ''}\n\n{meta.get('seconds')} s sound · Play / pause or "
                              "Open file")
            self.stapel.setCurrentWidget(self.bild)
            if self.player is not None:
                self.player.setLoops(1)   # a sound plays once (videos loop)
                self.player.setSource(QtCore.QUrl(self.ergebnis_url))
                self.player.play()
            else:
                self._extern()
        elif b.get("kind", "image") == "image":
            def laden():
                return requests.get(self.ergebnis_url, timeout=60).content

            def fertig(daten):
                if isinstance(daten, Exception):
                    self.info.setText(f"Result not loadable: {daten}")
                    return
                pm = QtGui.QPixmap()
                pm.loadFromData(daten)
                self.pixmap = pm
                self.stapel.setCurrentWidget(self.bild)
                self._skalieren()

            im_hintergrund(laden, fertig)
        elif self.player is not None:
            from PySide6 import QtMultimedia
            self.stapel.setCurrentWidget(self.video_widget)
            self.player.setLoops(QtMultimedia.QMediaPlayer.Infinite)
            self.player.setSource(QtCore.QUrl(self.ergebnis_url))
            self.player.play()
        else:
            self._extern()

    def _zeige_3d(self, url, lage="kamera"):
        """GLB in the WebGL viewer (gui\\viewer3d.html); without Qt WebEngine it opens in the browser."""
        if QtWebEngineWidgets is None:
            self._extern()
            return
        if self.viewer3d is None:
            self.viewer3d = QtWebEngineWidgets.QWebEngineView()
            self.viewer3d.setMinimumSize(420, 420)
            self.stapel.addWidget(self.viewer3d)
            self.viewer3d.loadFinished.connect(self._viewer_bereit)
            self._viewer_geladen = False
        self.stapel.setCurrentWidget(self.viewer3d)
        self._viewer_url, self._viewer_lage = url, lage
        if not self._viewer_geladen:
            with open(VIEWER_HTML, encoding="utf-8") as fh:
                html = fh.read()
            # base URL = API server: the page fetches the GLB from the same origin (/api/files/... needs no key)
            self.viewer3d.setHtml(html, QtCore.QUrl(self._url("/")))
        else:
            self._viewer_bereit(True)

    def _viewer_bereit(self, ok):
        self._viewer_geladen = bool(ok)
        if ok and getattr(self, "_viewer_url", None):
            self.viewer3d.page().runJavaScript(f"zeige({json.dumps(self._viewer_url)}, {json.dumps(self._viewer_lage)})")

    def _skalieren(self):
        if self.pixmap and not self.pixmap.isNull():
            ziel = self.bild.size() - QtCore.QSize(8, 8)
            self.bild.setPixmap(self.pixmap.scaled(ziel, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._skalieren()

    def _play(self):
        if self.player is None:
            return
        from PySide6 import QtMultimedia
        if self.player.playbackState() == QtMultimedia.QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _extern(self):
        url = getattr(self, "ergebnis_url", None)
        if url:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))

    def _ordner(self):
        from flux_server_gui import CONFIG_PFAD, lies_json  # noqa: PLC0415 - avoids an import cycle at start
        os.startfile(lies_json(CONFIG_PFAD, {}).get("output_dir", API_DIR))
