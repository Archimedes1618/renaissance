r"""Chat tab of the Renaissance GUI (since 09.12.2026): the chat models through the server's OpenAI-compatible endpoint
/v1/chat/completions (api\server.py), streamed.

FLUNG 8B writes 128 tokens at a time by denoising; with "Show denoising" the tab asks for the Renaissance preview
("preview": true) and shows the block that is being denoised, step by step, until it is committed to the answer.
ZAYA1.5 8B (since 12.12.2026) writes token by token on our own decode path; with "Think first" it reasons before it
answers, and the tab shows the reasoning live (streamed as "reasoning_content") and keeps it with the answer.
"""
import json
import threading
import time

import requests
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from erstellen import knopf

MODELLE = {
    "flung-8b": {
        "name": "FLUNG", "titel": "FLUNG 8B",
        "info": "Black Forest Labs' language flow model · non-commercial licence",
        "stufen": [("Quality – 64 steps per block", "quality"), ("Speed – 32 steps per block (about 1.3x faster)",
                                                                  "speed")],
        "max_tokens": 1024, "denoising": True, "denken": False, "ladezeit": 45,
        "leer": "*FLUNG writes 128 tokens at a time by denoising them all at once. The first answer loads the model "
                "(about 45 s); after that answers start within a few seconds.*",
    },
    "zaya1.5-8b": {
        "name": "ZAYA", "titel": "ZAYA1.5 8B",
        "info": "Zyphra's mixture-of-experts reasoning model · Apache 2.0",
        "stufen": [("Speed – int8 weights (about 220 tokens/s)", "speed"),
                   ("Quality – fp16 weights (about 160 tokens/s)", "quality")],
        "max_tokens": 4096, "denoising": False, "denken": True, "ladezeit": 60,
        "leer": "*ZAYA writes token by token on our own gfx906 decode path. With \"Think first\" it reasons before "
                "it answers (often several thousand tokens on harder questions). The first answer loads the model "
                "(about 60 s); follow-up questions only compute the new part of the conversation.*",
    },
}


class _Strom(QtCore.QObject):
    """Signals from the streaming thread into the GUI thread."""
    stueck = Signal(str)                # committed answer text
    denken = Signal(str)                # new reasoning text (ZAYA with thinking)
    vorschau = Signal(str, int, int)   # block being denoised, step, steps (FLUNG)
    fertig = Signal(object)            # {"finish_reason", "usage", "renaissance"}
    fehler = Signal(str)


class ChatSeite(QtWidgets.QWidget):
    def __init__(self, farben, api, server_laeuft, oeffne_modelle):
        super().__init__()
        self.C, self.api, self.server_laeuft, self.oeffne_modelle = farben, api, server_laeuft, oeffne_modelle
        self.nachrichten = []      # [{"role", "content"[, "reasoning", "modell"]}] of this chat
        self.bereit = {}           # model id -> downloaded? (from the catalogue)
        self._antwort = None       # running requests response (closing it stops the answer on the server)
        self._stopp = threading.Event()
        self._start = 0.0
        self._erstes = False

        lay = QtWidgets.QVBoxLayout(self)
        kopf = QtWidgets.QHBoxLayout()
        self.modell = QtWidgets.QComboBox()
        for mid, m in MODELLE.items():
            self.modell.addItem(m["titel"], mid)
        self.modell.setToolTip("Chat model. The conversation stays when you switch.")
        self.modell_info = QtWidgets.QLabel("")
        self.modell_info.setStyleSheet(f"color: {self.C['dim']};")
        self.b_neu = knopf("New chat", tip="Start an empty conversation")
        self.b_neu.clicked.connect(self.neuer_chat)
        kopf.addWidget(self.modell)
        kopf.addWidget(self.modell_info, 1)
        kopf.addWidget(self.b_neu)
        lay.addLayout(kopf)

        self.verlauf = QtWidgets.QTextBrowser()
        self.verlauf.setOpenExternalLinks(True)
        lay.addWidget(self.verlauf, 1)

        # live panel: denoising preview (FLUNG) or reasoning (ZAYA)
        self.vorschau_rahmen = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(self.vorschau_rahmen)
        vl.setContentsMargins(0, 0, 0, 0)
        vk = QtWidgets.QHBoxLayout()
        self.vorschau_titel = QtWidgets.QLabel("Denoising the next 128 tokens")
        self.vorschau_titel.setStyleSheet(f"color: {self.C['dim']};")
        self.vorschau_schritt = QtWidgets.QProgressBar()
        self.vorschau_schritt.setMaximumHeight(12)
        self.vorschau_schritt.setTextVisible(False)
        vk.addWidget(self.vorschau_titel)
        vk.addWidget(self.vorschau_schritt, 1)
        vl.addLayout(vk)
        self.vorschau = QtWidgets.QPlainTextEdit()
        self.vorschau.setReadOnly(True)
        self.vorschau.setMaximumHeight(110)
        self.vorschau.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.vorschau.setStyleSheet(f"color: {self.C['dim']};")
        vl.addWidget(self.vorschau)
        self.vorschau_rahmen.hide()
        lay.addWidget(self.vorschau_rahmen)

        # options
        opt = QtWidgets.QHBoxLayout()
        self.stufe = QtWidgets.QComboBox()
        self.max_tokens = QtWidgets.QSpinBox()
        self.max_tokens.setRange(128, 32768)
        self.max_tokens.setSingleStep(256)
        self.max_tokens.setSuffix(" tokens max.")
        self.zeigen = QtWidgets.QCheckBox("Show denoising")
        self.zeigen.setChecked(True)
        self.zeigen.setToolTip("Shows the block of 128 tokens while FLUNG denoises it, step by step "
                               "(the Renaissance preview of the chat endpoint).")
        self.denken = QtWidgets.QCheckBox("Think first")
        self.denken.setToolTip("ZAYA reasons before it answers (better on maths and tricky questions, but often "
                               "thousands of tokens). The reasoning is shown live and kept with the answer.")
        self.denken_zeigen = QtWidgets.QCheckBox("Show thinking in the chat")
        self.denken_zeigen.setToolTip("Shows the full reasoning above each answer instead of only its length.")
        self.denken_zeigen.toggled.connect(lambda _x: self._zeichnen())
        self.system = QtWidgets.QLineEdit()
        self.system.setPlaceholderText("optional system prompt")
        opt.addWidget(self.stufe)
        opt.addWidget(self.max_tokens)
        opt.addWidget(self.zeigen)
        opt.addWidget(self.denken)
        opt.addWidget(self.denken_zeigen)
        opt.addWidget(self.system, 1)
        lay.addLayout(opt)

        # input
        ein = QtWidgets.QHBoxLayout()
        self.eingabe = QtWidgets.QPlainTextEdit()
        self.eingabe.setMaximumHeight(90)
        knoepfe = QtWidgets.QVBoxLayout()
        self.b_senden = knopf("Send", primaer=True)
        self.b_senden.clicked.connect(self.senden)
        self.b_stopp = knopf("Stop", tip="Stops the answer")
        self.b_stopp.setEnabled(False)
        self.b_stopp.clicked.connect(self.stoppen)
        knoepfe.addWidget(self.b_senden)
        knoepfe.addWidget(self.b_stopp)
        ein.addWidget(self.eingabe, 1)
        ein.addLayout(knoepfe)
        lay.addLayout(ein)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Return"), self.eingabe, activated=self.senden)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Enter"), self.eingabe, activated=self.senden)

        self.info = QtWidgets.QLabel("")
        self.info.setStyleSheet(f"color: {self.C['dim']};")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        self.uhr = QtCore.QTimer(self)
        self.uhr.setInterval(1000)
        self.uhr.timeout.connect(self._warte_hinweis)
        self.strom = _Strom()
        self.strom.stueck.connect(self._stueck)
        self.strom.denken.connect(self._denken)
        self.strom.vorschau.connect(self._vorschau)
        self.strom.fertig.connect(self._fertig)
        self.strom.fehler.connect(self._fehler)
        self.modell.currentIndexChanged.connect(self._modell_gewechselt)
        self._modell_gewechselt()

    # -- model ----------------------------------------------------------------------------------------------------
    def _m(self):
        return MODELLE[self.modell.currentData()]

    def _modell_gewechselt(self, *_):
        m = self._m()
        self.stufe.clear()
        for name, wert in m["stufen"]:
            self.stufe.addItem(name, wert)
        self.max_tokens.setValue(m["max_tokens"])
        self.zeigen.setVisible(m["denoising"])
        self.denken.setVisible(m["denken"])
        self.denken_zeigen.setVisible(m["denken"])
        self.eingabe.setPlaceholderText(f"Message {m['name']} …  (Ctrl+Enter sends)")
        self._info_setzen()
        self._zeichnen()

    def _info_setzen(self):
        mid = self.modell.currentData()
        bereit = self.bereit.get(mid)
        zustand = "" if bereit is None else (" · ready" if bereit else " · not downloaded yet (Models tab)")
        self.modell_info.setText(MODELLE[mid]["info"] + zustand)

    def katalog_setzen(self, katalog):
        for mid in MODELLE:
            m = next((m for m in katalog if m["id"] == mid), None)
            self.bereit[mid] = bool(m and m["ready"])
        self._info_setzen()

    # -- conversation -------------------------------------------------------------------------------------------
    def _zeichnen(self):
        if not self.nachrichten:
            self.verlauf.setMarkdown(self._m()["leer"])
            return
        teile = []
        for m in self.nachrichten:
            if m["role"] == "user":
                teile.append(f"**You**\n\n{m['content']}")
                continue
            wer = f"**{MODELLE.get(m.get('modell'), self._m())['name']}**"
            block = [wer]
            r = m.get("reasoning") or ""
            if r:
                if self.denken_zeigen.isChecked():
                    block.append("\n".join("> " + z if z.strip() else ">" for z in r.splitlines()))
                else:
                    block.append(f"*Thought for {m.get('reasoning_tokens') or len(r.split())} "
                                 f"{'tokens' if m.get('reasoning_tokens') else 'words'}*")
            block.append(m["content"] if m["content"] else "*…*")
            teile.append("\n\n".join(block))
        self.verlauf.setMarkdown("\n\n---\n\n".join(teile))
        sb = self.verlauf.verticalScrollBar()
        sb.setValue(sb.maximum())

    def neuer_chat(self):
        if self._antwort is not None:
            self.stoppen()
        self.nachrichten = []
        self.vorschau_rahmen.hide()
        self.info.setText("")
        self._zeichnen()

    def senden(self):
        text = self.eingabe.toPlainText().strip()
        if not text or self._antwort is not None or not self.b_senden.isEnabled():
            return
        mid, m = self.modell.currentData(), self._m()
        if not self.server_laeuft():
            self.info.setText("The server is not running. Start it at the top of the window.")
            return
        if self.bereit.get(mid) is False:
            self.info.setText(f"{m['titel']} is not downloaded yet.")
            self.oeffne_modelle()
            return
        self.eingabe.clear()
        self.nachrichten.append({"role": "user", "content": text})
        verlauf = ([{"role": "system", "content": self.system.text().strip()}] if self.system.text().strip() else []) \
            + [{"role": x["role"], "content": x["content"]} for x in self.nachrichten]
        self.nachrichten.append({"role": "assistant", "content": "", "reasoning": "", "modell": mid})
        self._zeichnen()
        body = {"model": mid, "messages": verlauf, "stream": True, "stage": self.stufe.currentData(),
                "max_tokens": self.max_tokens.value(), "stream_options": {"include_usage": True}}
        if m["denoising"]:
            body["preview"] = self.zeigen.isChecked()
        if m["denken"]:
            body["thinking"] = self.denken.isChecked()
        self._stopp.clear()
        self.b_senden.setEnabled(False)
        self.b_stopp.setEnabled(True)
        self.modell.setEnabled(False)
        self._start, self._erstes = time.time(), False
        self.info.setText("Waiting for the answer …")
        self.uhr.start()
        threading.Thread(target=self._lauf, args=(body,), daemon=True).start()

    def _lauf(self, body):
        ergebnis = {}
        try:
            r = self.api("POST", "/v1/chat/completions", json=body, stream=True, timeout=(10, 3600))
            self._antwort = r
            if r.status_code != 200:
                try:
                    meldung = r.json().get("error", {}).get("message") or r.text
                except ValueError:
                    meldung = r.text
                self.strom.fehler.emit(f"HTTP {r.status_code}: {meldung[:300]}")
                return
            r.encoding = "utf-8"
            for zeile in r.iter_lines(decode_unicode=True):
                if self._stopp.is_set():
                    break
                if not zeile or not zeile.startswith("data: "):
                    continue
                daten = zeile[6:]
                if daten == "[DONE]":
                    break
                c = json.loads(daten)
                if c.get("error"):
                    self.strom.fehler.emit(c["error"].get("message") or "error")
                    return
                if c.get("renaissance_preview"):
                    v = c["renaissance_preview"]
                    self.strom.vorschau.emit(v.get("text", ""), int(v.get("step") or 0), int(v.get("total") or 0))
                if c.get("usage"):
                    ergebnis["usage"] = c["usage"]
                for wahl in c.get("choices") or []:
                    delta = wahl.get("delta") or {}
                    if delta.get("reasoning_content"):
                        self.strom.denken.emit(delta["reasoning_content"])
                    if delta.get("content"):
                        self.strom.stueck.emit(delta["content"])
                    if wahl.get("finish_reason"):
                        ergebnis.update(finish_reason=wahl["finish_reason"], renaissance=c.get("renaissance") or {})
            if self._stopp.is_set():
                ergebnis["finish_reason"] = "stopped"
            self.strom.fertig.emit(ergebnis)
        except (requests.RequestException, ValueError, AttributeError) as e:
            if self._stopp.is_set():
                self.strom.fertig.emit({"finish_reason": "stopped"})
            else:
                self.strom.fehler.emit(f"Connection error: {e}")
        finally:
            r = self._antwort
            self._antwort = None
            if r is not None:
                try:
                    r.close()
                except Exception:  # noqa: BLE001
                    pass

    def stoppen(self):
        self._stopp.set()
        r = self._antwort
        if r is not None:
            try:
                r.close()  # the server notices the closed stream and stops the answer
            except Exception:  # noqa: BLE001
                pass
        self.info.setText("Stopping …")

    # -- signals from the stream --------------------------------------------------------------------------------
    def _warte_hinweis(self):
        if self._erstes:
            if self.nachrichten and self.nachrichten[-1].get("reasoning") and not self.nachrichten[-1]["content"]:
                self.info.setText(f"Thinking … {time.time() - self._start:.0f} s")
            return
        s = time.time() - self._start
        m = self._m()
        if s > 5:
            self.info.setText(f"Waiting for the answer … {s:.0f} s  (the first answer after a server start or "
                              f"after image jobs loads {m['name']}, about {m['ladezeit']} s)")

    def _stueck(self, text):
        self._erstes = True
        self.nachrichten[-1]["content"] += text
        if not self._m()["denoising"]:
            self.vorschau_rahmen.hide()
        else:
            self.vorschau.clear()
        self._zeichnen()
        self.info.setText(f"Writing … {time.time() - self._start:.0f} s")

    def _denken(self, text):
        self._erstes = True
        self.nachrichten[-1]["reasoning"] = self.nachrichten[-1].get("reasoning", "") + text
        self.vorschau_rahmen.show()
        self.vorschau_schritt.hide()
        n = len(self.nachrichten[-1]["reasoning"].split())
        self.vorschau_titel.setText(f"Thinking · {n} words")
        self.vorschau.setPlainText(self.nachrichten[-1]["reasoning"][-3000:])
        sb = self.vorschau.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _vorschau(self, text, schritt, schritte):
        if not self.zeigen.isChecked():
            return
        if not self._erstes:
            self.info.setText("Writing …")
        self._erstes = True
        self.vorschau_rahmen.show()
        self.vorschau_schritt.show()
        self.vorschau_schritt.setRange(0, max(1, schritte))
        self.vorschau_schritt.setValue(schritt)
        self.vorschau_titel.setText(f"Denoising the next 128 tokens · step {schritt}/{schritte}")
        self.vorschau.setPlainText(text)

    def _ende(self):
        self.uhr.stop()
        self.b_senden.setEnabled(True)
        self.b_stopp.setEnabled(False)
        self.modell.setEnabled(True)
        self.vorschau_rahmen.hide()
        self.eingabe.setFocus()

    def _fertig(self, e):
        self._ende()
        r = e.get("renaissance") or {}
        letzte = self.nachrichten[-1]
        if e.get("finish_reason") != "stopped":
            if r.get("text"):
                letzte["content"] = r["text"]  # the server's complete answer wins over the streamed pieces
            if r.get("reasoning"):
                letzte["reasoning"] = r["reasoning"]
        if r.get("reasoning_tokens"):
            letzte["reasoning_tokens"] = r["reasoning_tokens"]
        if not letzte["content"]:
            letzte["content"] = "*(stopped)*" if e.get("finish_reason") == "stopped" else "*(no answer)*"
        self._zeichnen()
        teile = [f"{time.time() - self._start:.1f} s"]
        if e.get("usage"):
            teile.append(f"{e['usage'].get('completion_tokens')} tokens")
        if r.get("reasoning_tokens"):
            teile.append(f"{r['reasoning_tokens']} of them thinking")
        if r.get("tok_s"):
            teile.append(f"{r['tok_s']} tok/s")
        if r.get("steps"):
            teile.append(f"{r['steps']} steps")
        if r.get("nfe_per_block"):
            teile.append(f"{r['nfe_per_block']:.0f} forwards per block")
        if r.get("stage"):
            teile.append({"speed": "int8", "quality": "fp16"}.get(r["stage"], r["stage"]))
        if r.get("cached_tokens"):
            teile.append(f"{r['cached_tokens']} prompt tokens reused")
        grund = {"length": "stopped at the token limit", "stopped": "stopped"}.get(e.get("finish_reason"))
        self.info.setText(" · ".join(teile) + (f" · {grund}" if grund else ""))

    def _fehler(self, text):
        self._ende()
        if self.nachrichten and self.nachrichten[-1]["role"] == "assistant" and not self.nachrichten[-1]["content"]:
            self.nachrichten.pop()
        self._zeichnen()
        self.info.setText(f"<b>Error:</b> {text}")
