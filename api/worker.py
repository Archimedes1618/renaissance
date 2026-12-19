"""GPU-Worker des flux-train-API-Servers: haelt FLUX.2-klein-base-4B, Text-Encoder und VAE resident auf einer MI50
und holt sich Auftraege vom Server (127.0.0.1). Wird vom Server ueber zluda.exe gestartet (ein Prozess je Karte,
Kartenwahl per HIP_VISIBLE_DEVICES, im Prozess immer cuda:0).

Rechnung wie musubi flux_2_generate_image.py (gleiche Funktionen aus flux2_utils): Startrauschen auf der CPU mit
festem torch.Generator, CFG mit Negativ-Prompt "" (wie diffusers; bis 28.11.2026 " "), Referenzbilder als zusaetzliche Latent-Sequenz (FLUX.2-Edit,
kein img2img). LoRAs werden seit 05.12.2026 standardmaessig in die Gewichte gemergt (Config "lora_hook": "merge", ~3 s je Wechsel,
Originale bitgleich aus der DiT-Datei zurueck); "neu"/"alt" rechnen sie per Forward-Hook dazu.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from collections import OrderedDict

# musubi und scripts aus demselben Checkout wie dieser Worker (auch ein Worktree mit eigenen Aenderungen)
_WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_WURZEL, "musubi-tuner", "src"))
sys.path.insert(0, os.path.join(_WURZEL, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, PngImagePlugin
from safetensors.torch import load_file

from musubi_tuner.flux_2 import flux2_utils
from musubi_tuner.flux_2 import flux2_models
import vae_schnell  # VAE: fp16-Decoder, Shift-Faltung, Attention in Bloecken (Modus je Auftrag)
import flash_gfx906  # Turbo-Schalter je Auftrag (flash_gfx906.TURBO)
import w8a8  # Turbo "voll": Linear-Schichten in int8 (w8a8.AKTIV)
import lora_formate
import modelle  # Modellkatalog und Pfade (seit 08.12.2026)
import qk_rope  # QK-Norm + RoPE als ein Kernel (Plan Ansatz 7)
import gate_res  # Dequant + Gate + Residual als ein Kernel (Plan Ansatz 7)
import ln_mod  # LayerNorm + Modulation + int8-Quant als ein Kernel (Plan Ansatz 7)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# Turbo-Stufen (02.12.2026, Messung MESSWERTE.md 4.5: 1024 px, 20 Schritte, Lauf-Sheets, Abstand zu Gold):
#   hd          keine Quantisierung (mit v7: ~112 s Entrauschen, 36-42 dB); bitgleich zum main-Branch (STUFEN_EXAKT)
#   hdfast      wie hd, mit LoRA-Merge und allen Fusionskerneln (~10 % schneller, gleich nah an Gold; 05.12.2026)
#   quality    erste 40 % der Schritte ohne int8, danach W8A8 (~85 s, ~30 dB)
#   speed       W8A8 (~68 s, ~25 dB)
#   superspeed  W8A8 + int8-Q·K^T (~65 s, ~25 dB)
# SmoothQuant ist seit 05.12.2026 standardmaessig aus (MESSWERTE.md 4.7: 20 Motive, 180 Faelle, Gewinn im Median
# -0,5 bis -1 dB, wirkt eher wie ein anderer Seed; dazu 3,4 GB und der Einbruch bei 2048 px). Config "smoothquant":
# true (Standarddatei) oder ein Pfad schaltet die Glaettung fuer speed/superspeed wieder ein.
# Die alten Werte true / "w8a8" / "voll" bleiben unveraendert (ohne Glaettung). Den Attention-Kernel (v7 fuer die
# Stufen) setzt der Server; v6 bleibt je Auftrag waehlbar.
STUFEN = {"hd": (None, False, 0.0), "hdfast": (None, False, 0.0), "quality": ("w8a8", False, None),
          "speed": ("w8a8", True, 0.0), "superspeed": ("voll", True, 0.0)}
# Seit 05.12.2026 (docs\zusammenfassung_presets.md): "hd" rechnet bitgleich zum main-Branch - LoRA per Hook "alt",
# ohne die nicht bitgleichen Fusionskernel qk_rope und ln_mod (gate_res/swiglu sind bitgleich und bleiben).
# "hdfast" = hd mit LoRA-Merge und allen Fusionskerneln: ~10 % schneller, gegen Gold gleich nah (MESSWERTE 4.10,
# 4.8, docs\zusammenfassung_presets.md), aber nicht bitgleich. Die uebrigen Stufen wie die Config (lora_hook usw.).
STUFEN_EXAKT = {"hd"}
QUALITY_FP16_ANTEIL = 0.4  # gemessen: 8 von 20 Schritten; Config "quality_fp16_share"
SMOOTHQUANT_STANDARD = r"kalibrierung\smoothquant_v4ext2.pt"  # relativ zu api\; Config "smoothquant" (Standard aus)
SMOOTHQUANT_PFAD = None  # gesetzt von lade_dit, wenn die Kalibrierdatei da ist (Satz wird bei Bedarf angelegt)
# Vor dem VAE-Decode wird der Satz freigegeben, wenn der Decode viel Speicher braucht: VAE nicht "fp16" oder Bild
# groesser als 1600x1600 px (gemessen v7 voll: Decode-Spitze 1664 px 25,3 GB; 2048 px hochgerechnet ~28 GB, mit
# Satz ~31,5 GB > ~30 GB Grenze). Neu anlegen kostet ~1 s, bei solchen Bildern (>= 300 s) vernachlaessigbar.
GLATT_FREI_AB_PIXEL = 1600 * 1600
# LoRA-Rechnung (05.12.2026, docs\plan_flux2_optimierung.md Ansaetze 1 und 4; Config "lora_hook").
# "neu" = Skala in B eingerechnet, A-Matrizen eines Moduls (z. B. die qkv-Drittel) gestapelt, ein GEMM fuer x·A^T, dann addmm_ direkt in die Ausgabe bzw. ihr
# Spalten-Teilstueck (kein Zwischentensor, keine torch.cat-Kopien). "alt" = Rechnung bis 04.12.2026.
# "merge" (Ansatz 4): W + Summe s*w*B*A in fp32 aus den Originalgewichten der DiT-Datei, daraus fp16-Gewichte und
# int8-Satz neu; kein Hook. Zuruecksetzen laedt die Originale wieder aus der Datei (bitgleich zum Laden).
LORA_HOOK = os.environ.get("FT_LORA_HOOK", "merge")  # Standard seit 05.12.2026 (MESSWERTE.md 4.8)
# Text kuerzen (05.12.2026, Plan Ansatz 5, Versuch): Der Qwen3-Encoder paddet auf 512 Token, der DiT bekommt keine Maske
# und rechnet alle 512 Positionen mit. True = nur die echten Token (Attention-Maske des Tokenizers) an den DiT geben,
# mit ihren Original-Positionen (l-Koordinate in ctx_ids), damit RoPE gleich bleibt. Zahl N > 1 = die ersten
# max(echte, N) Positionen behalten (ein Teil der Pad-Token bleibt; Padding rechts, also exakt dieselben Zustaende).
# Je Auftrag "text_kurz" (Server: Request-Parameter bzw. defaults.text_kurz, erlaubt 256/128; Performance-Stellschraube,
# MESSWERTE.md 4.9). FT_TEXT_KURZ nur fuer Tests (dort auch 1 = nur echte Token, entstellt die Bilder). Standard aus.
# Bewusst keine Worker-Config: der Wert muss im Auftrag stehen, sonst passt der Cache-Schluessel des Servers nicht.
TEXT_KURZ = int(os.environ.get("FT_TEXT_KURZ") or 0)  # 0 = aus, 1 = nur echte Token, N = mindestens N Positionen
# Gegenprobe (nur Messung, spart keine Zeit): 512 Positionen behalten, die Pad-Zustaende aber auf 0 setzen
# (Auftrag "text_null" bzw. FT_TEXT_NULL=1). Zeigt, ob die Pad-Token mit ihrem Inhalt wirken oder nur als Plaetze.
TEXT_NULL = os.environ.get("FT_TEXT_NULL") == "1"
# Referenz-K/V-Cache (05.12.2026, Plan Ansatz 9, flux2_models.FtRefCache): Referenz-Token nur alle N Schritte voll
# rechnen (Schritt 0, N, 2N, ...), dazwischen nur deren K/V aus dem letzten vollen Schritt. Naeherung, anderes Bild.
# Je Auftrag "ref_cache": N (0 = aus); FT_REF_CACHE nur fuer Tests. Wie text_kurz keine Worker-Config (Cache-Schluessel).
REF_CACHE = int(os.environ.get("FT_REF_CACHE") or 0)


# QK-Norm + RoPE (+ q/k/v-Verkettung im Doppelblock) als ein Kernel (05.12.2026, Plan Ansatz 7, scripts\qk_rope.py):
# ersetzt ~15 PyTorch-Kernel je Block mit fp32-Zwischentensoren. Gleiche Rundungspunkte wie PyTorch, nur die Summe
# fuer die RMS-Norm in anderer Reihenfolge. Nur mixed (fp16-qkv); Gold/fp32 und Training rechnen wie bisher.
# Config "qk_rope" (fehlt = an), FT_QK_ROPE=0 schaltet fuer Tests ab.
def qk_rope_setzen(an):
    flux2_models.FT_QK_ROPE = qk_rope.anwenden if an else None


QK_ROPE_AN = os.environ.get("FT_QK_ROPE", "1") == "1"  # Config-Stand; je Auftrag aus fuer STUFEN_EXAKT
qk_rope_setzen(QK_ROPE_AN)


# x + gate * linear(eingang) als ein Kernel (05.12.2026, Plan Ansatz 7, scripts\gate_res.py): int8-Dequant bzw.
# fp16-Ausgabe, Gate und Residual-Addition direkt in den fp32-Residual-Strom; gleiche Rundungspunkte wie PyTorch.
# Nur ohne Forward-Hooks an der Schicht (LoRA "merge"), sonst PyTorch-Weg. Config "gate_res" (fehlt = an),
# FT_GATE_RES=0 schaltet fuer Tests ab.
def gate_res_setzen(an):
    flux2_models.FT_GATE_RES = gate_res.anwenden if an else None


gate_res_setzen(os.environ.get("FT_GATE_RES", "1") == "1")


# SwiGLU + Verkettung + int8-Quantisierung vor linear2 bzw. mlp[2] in einem Kernel (05.12.2026, Plan Ansatz 7,
# scripts\gate_res.anwenden_swiglu), danach wie gate_res. Braucht gate_res. Config "swiglu" (fehlt = an),
# FT_SWIGLU=0 schaltet fuer Tests ab.
def swiglu_setzen(an):
    flux2_models.FT_SWIGLU_RES = gate_res.anwenden_swiglu if an else None


swiglu_setzen(os.environ.get("FT_SWIGLU", "1") == "1")


# LayerNorm + Modulation + int8-Quantisierung (bzw. fp16-Wandlung) vor linear1, qkv und mlp[0] in einem Kernel
# (05.12.2026, Plan Ansatz 7, scripts\ln_mod.py). Nicht bitgleich (Mittelwert/Varianz in anderer Reihenfolge als
# PyTorchs Welford). Config "ln_mod" (fehlt = an), FT_LN_MOD=0 schaltet fuer Tests ab.
def ln_mod_setzen(an):
    flux2_models.FT_LN_MOD = ln_mod.anwenden if an else None


LN_MOD_AN = os.environ.get("FT_LN_MOD", "1") == "1"  # Config-Stand; je Auftrag aus fuer STUFEN_EXAKT
HADAMARD_AN = True  # Config "hadamard": int8-Gewichte und -Aktivierungen Hadamard-rotiert (scripts\w8a8.py)
ln_mod_setzen(LN_MOD_AN)


def text_maske(embedder, prompt, mindest=1):
    """Bool-Maske [512] der echten Token, genau wie Qwen3Embedder.forward tokenisiert (Chat-Vorlage, Padding).
    mindest > 1: zusaetzlich die ersten mindest Positionen (Padding rechts: Pad-Token direkt hinter dem Text)."""
    tok = embedder.tokenizer
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    enc = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=embedder.max_length)
    m = enc["attention_mask"][0].bool()
    if mindest > 1:
        m[:mindest] = True
    return m


def text_kuerzen(ctx, ctx_ids, maske):
    """ctx [1, 512, D], ctx_ids [1, 512, 4] -> nur die Positionen der Maske (Reihenfolge und l-Koordinate bleiben)."""
    idx = maske.nonzero().flatten().to(ctx.device)
    return ctx.index_select(1, idx), ctx_ids.index_select(1, idx)


def smoothquant_bereitstellen(modell, noetig):
    """SmoothQuant-Satz anlegen (noetig) oder freigeben (nicht noetig). Liefert True, wenn er bereitsteht."""
    if noetig and not w8a8.GLATT_SCHICHTEN and SMOOTHQUANT_PFAD:
        t0 = time.time()
        n = w8a8.glaetten_laden(modell, SMOOTHQUANT_PFAD)
        log(f"SmoothQuant-Satz angelegt: {n} Schichten ({time.time() - t0:.1f} s)")
    elif not noetig and w8a8.GLATT_SCHICHTEN:
        w8a8.glaetten_frei(modell)
        log("SmoothQuant-Satz freigegeben")
    return bool(w8a8.GLATT_SCHICHTEN)


def turbo_stufe(turbo, schritte):
    """Auftragswert "turbo" -> (Basis True/"w8a8"/"voll"/None, SmoothQuant ja/nein, fp16-Schritte am Anfang)."""
    if turbo in STUFEN:
        basis, glatt, anteil = STUFEN[turbo]
        if anteil is None:
            anteil = QUALITY_FP16_ANTEIL
        n = min(schritte - 1, max(1, round(schritte * anteil))) if anteil and schritte > 1 else 0
        return basis, glatt, n
    return (turbo if turbo in (True, "w8a8", "voll") else None), False, 0


def rocblas_ohne_atomics():
    """rocBLAS darf standardmaessig GEMM-Kernel mit atomarer Teilsummen-Addition waehlen; deren Summationsreihenfolge
    schwankt von Lauf zu Lauf. Gesehen 01.12.2026 bei der Shift-Faltung des VAE (kleines K, sehr grosses N): Kodieren
    des Referenzbilds um ~2e-6 verschieden, nach bf16 andere Referenz-Tokens -> Aktions-Sheets nicht reproduzierbar
    (~40 dB). ZLUDA reicht cublasSetAtomicsMode nicht durch, das cuBLAS-Handle von PyTorch ist aber ein rocBLAS-Handle.
    Kostet nichts beim DiT, 2-5 % bei der Shift-Faltung (api\\test_atomics_tempo.py, test_determinismus_ref.py)."""
    import ctypes

    rb = ctypes.CDLL(os.path.join(os.environ.get("HIP_PATH", os.path.join(_WURZEL, "hip57", "Program Files 64", "AMD", "ROCm", "5.7")),
                                  "bin", "rocblas.dll"))
    h = ctypes.c_void_p(torch.cuda.current_blas_handle())
    modus = ctypes.c_int(-1)
    st = rb.rocblas_set_atomics_mode(h, ctypes.c_int(0))  # 0 = rocblas_atomics_not_allowed
    rb.rocblas_get_atomics_mode(h, ctypes.byref(modus))
    if st != 0 or modus.value != 0:
        raise RuntimeError(f"rocblas_set_atomics_mode: Status {st}, Modus {modus.value}")
    log("rocBLAS: Atomics aus (GEMMs bitweise reproduzierbar)")


class Server:
    def __init__(self, url, token, wid):
        self.url, self.wid = url.rstrip("/"), wid
        self.s = requests.Session()
        self.s.headers["X-Internal-Token"] = token

    def post(self, pfad, daten, timeout=60):
        r = self.s.post(f"{self.url}/internal/{pfad}", json={"wid": self.wid, **daten}, timeout=timeout)
        r.raise_for_status()
        return r.json()


class Abbruch(Exception):
    pass


class LoraSchalter:
    """Rechnet aktive LoRAs per Forward-Hook auf die Ausgaben der nn.Linear-Module (oder mergt sie, LORA_HOOK)."""

    def __init__(self, modell, dtype, device, cache_groesse, dit_pfad=None):
        self.dtype, self.device, self.cache_groesse = dtype, device, cache_groesse
        self.modell, self.dit_pfad = modell, dit_pfad
        self.gemergt = set()  # Module, deren Gewichte gerade eine LoRA enthalten
        self.module = {n: m for n, m in modell.named_modules() if isinstance(m, torch.nn.Linear)}
        self.formen = {n: (m.out_features, m.in_features) for n, m in self.module.items()}
        self.aktiv = {}
        self.aktiv_sig = ()
        self.aktiv_form = LORA_HOOK
        # sig -> (Hook-Form, Daten): "alt" {modul: [(A, B, skala, bereich)]}, "neu" {modul: (A_alle, teile)}
        self.cache = OrderedDict()
        for n, m in self.module.items():
            m.register_forward_hook(self._hook(n))

    def _hook(self, name):
        def hook(mod, inp, out):
            liste = self.aktiv.get(name)
            if not liste:
                return None
            x = inp[0]
            if self.aktiv_form == "alt":
                for A, B, skala, bereich in liste:
                    d = F.linear(F.linear(x, A), B)
                    if skala != 1.0:
                        d = d * skala
                    if bereich is None:
                        out = out + d
                    else:
                        out = torch.cat((out[..., : bereich[0]], out[..., bereich[0]: bereich[1]] + d,
                                         out[..., bereich[1]:]), -1)
                return out
            # neu: out += (x·A^T)·(s·B)^T in place, je Ausgabebereich ein GEMM mit beta = 1
            if not out.is_contiguous():
                out = out.contiguous()
            o2d = out.view(-1, out.shape[-1])
            x2d = x.reshape(-1, x.shape[-1])
            for (A_alle, teile), gewicht in liste:
                xa = F.linear(x2d, A_alle)
                if xa.dtype != o2d.dtype:
                    xa = xa.to(o2d.dtype)
                for bereich, r0, r1, Bt in teile:
                    ziel = o2d if bereich is None else o2d[:, bereich[0]: bereich[1]]
                    ziel.addmm_(xa[:, r0:r1], Bt if Bt.dtype == o2d.dtype else Bt.to(o2d.dtype), alpha=gewicht)
            return out

        return hook

    def _plan(self, zuord):
        """{modul: [(A, B, skala, bereich)]} -> {modul: (A_alle [R, in], [(bereich, r0, r1, (skala·B)^T [r, aus])])}.
        Eintraege mit gleichem Ausgabebereich teilen sich ein GEMM (B nebeneinander, A untereinander)."""
        plan = {}
        for ziel, liste in zuord.items():
            gruppen = OrderedDict()
            for A, B, s, b in liste:
                gruppen.setdefault(b, []).append((A, B, s))
            As, teile, r = [], [], 0
            for b, eintraege in gruppen.items():
                r0 = r
                Bs = []
                for A, B, s in eintraege:
                    As.append(A.to(self.device, self.dtype))
                    Bs.append((B.to(self.device, torch.float32) * s).to(self.dtype))
                    r += A.shape[0]
                teile.append((b, r0, r, torch.cat(Bs, dim=1).t().contiguous()))
            plan[ziel] = (torch.cat(As, dim=0).contiguous(), teile)
        return plan

    def _gewichte_setzen(self, deltas):
        """Merge: fuer alle Module in deltas und alle bisher gemergten die Originale aus der DiT-Datei laden
        (bf16 -> fp32 wie beim Laden), deltas [(A, B, faktor, bereich)] in fp32 addieren, dann fp16-Gewicht und
        int8-Satz neu (w8a8.quant_gewicht aus fp32, wie w8a8.einbauen; rotierte Schichten rotiert). Ohne deltas: bitgleich zum Ladezustand."""
        from safetensors import safe_open

        if not self.dit_pfad:
            raise RuntimeError("LoRA-Merge braucht den Pfad der DiT-Datei (LoraSchalter dit_pfad)")
        namen = sorted(set(self.gemergt) | set(deltas))
        if not namen:
            return
        t0 = time.time()
        # bis alles gesetzt ist, gelten alle beruehrten Module als gemergt (bricht es ab, setzt der naechste Aufruf
        # sie zurueck) und kein LoRA-Satz als aktiv
        self.gemergt = set(namen)
        self.aktiv_sig = None
        paneele = any(isinstance(getattr(m, "_w8", None), w8a8.Paneele) for m in self.modell.modules())
        with torch.no_grad(), safe_open(self.dit_pfad, framework="pt", device="cpu") as f:
            for name in namen:
                m = self.module[name]
                w32 = f.get_tensor(name + ".weight").to(self.device, torch.float32)
                for A, B, faktor, bereich in deltas.get(name, []):
                    d = (B.to(torch.float32) @ A.to(torch.float32)) * faktor
                    if bereich is None:
                        w32 += d
                    else:
                        w32[bereich[0]: bereich[1]] += d
                    del d
                if getattr(m, "_w8_eingebaut", False) and hasattr(m, "_w8"):
                    m._w8, m._sw = w8a8.quant_gewicht(w8a8.had_rot(w32) if getattr(m, "_had", False) else w32)
                m.weight.data.copy_(w32.to(m.weight.dtype))
                del w32
        if paneele:  # neu quantisierte Saetze wieder ins Paneel-Layout (eigener GEMM, scripts\w8a8_gemm.py)
            w8a8.paneele_einbauen(self.modell)
        if w8a8.GLATT_SCHICHTEN:  # SmoothQuant-Satz stammt aus den alten Gewichten: freigeben, bei Bedarf neu
            w8a8.glaetten_frei(self.modell)
        self.gemergt = {n for n in deltas if deltas[n]}
        torch.cuda.empty_cache()
        log(f"LoRA-Gewichte gesetzt: {len(self.gemergt)} Module gemergt, {len(namen)} neu ({time.time() - t0:.1f} s)")

    def _lade(self, eintrag, hook):
        sig = eintrag["sig"]
        form = "alt" if hook in ("alt", "merge") else hook  # merge braucht die Rohform (A, B, s, bereich)
        if sig in self.cache and self.cache[sig][0] == form:
            self.cache.move_to_end(sig)
            return self.cache[sig][1]
        t0 = time.time()
        sd = load_file(eintrag["path"])
        alpha = lora_formate.standard_alpha(eintrag["path"]) if lora_formate.erkenne_format(sd.keys()) == "peft" else None
        zuord = lora_formate.zuordnen(sd, self.formen, alpha)
        if form == "alt":
            gpu = {
                ziel: [(A.to(self.device, self.dtype), B.to(self.device, self.dtype), s, b) for A, B, s, b in liste]
                for ziel, liste in zuord.items()
            }
        else:
            gpu = self._plan(zuord)
        del sd, zuord
        self.cache.pop(sig, None)
        self.cache[sig] = (form, gpu)
        while len(self.cache) > self.cache_groesse:
            alt, _ = self.cache.popitem(last=False)
            log("LoRA aus dem Cache entfernt:", alt)
        log(f"LoRA geladen: {eintrag['id']} ({len(gpu)} Module, {time.time() - t0:.1f} s)")
        return gpu

    def setze(self, loras, hook=None):
        """hook: "merge" | "neu" | "alt" fuer diesen Auftrag (Standard LORA_HOOK aus der Config; Stufe hd: "alt").
        Wechsel zwischen merge und Hook laedt die Originalgewichte neu (~3 s)."""
        hook = hook or LORA_HOOK
        sig = tuple((l["sig"], float(l["weight"])) for l in loras)
        if sig == self.aktiv_sig and self.aktiv_form == hook:
            return
        aktiv = {}
        if hook == "merge":
            deltas = {}
            for l in loras:
                for ziel, daten in self._lade(l, hook).items():
                    deltas.setdefault(ziel, []).extend((A, B, s * float(l["weight"]), b) for A, B, s, b in daten)
            self._gewichte_setzen(deltas)
            self.aktiv, self.aktiv_sig, self.aktiv_form = {}, sig, hook
            return
        if self.gemergt:  # vorher gemergt: Originalgewichte zurueck
            self._gewichte_setzen({})
        for l in loras:
            w = float(l["weight"])
            for ziel, daten in self._lade(l, hook).items():
                if hook == "alt":
                    aktiv.setdefault(ziel, []).extend((A, B, s * w, b) for A, B, s, b in daten)
                else:  # Gewicht als alpha des addmm_ (Skala steckt schon in B)
                    aktiv.setdefault(ziel, []).append((daten, w))
        self.aktiv, self.aktiv_sig, self.aktiv_form = aktiv, sig, hook

    def cache_sigs(self):
        return list(self.cache.keys())

    def gemergte_sigs(self):
        """Merge-Betrieb: LoRA-Signaturen, die gerade in den Gewichten stecken (fuer die Auftragswahl); sonst None."""
        if self.aktiv_form != "merge" or self.aktiv_sig is None:
            return None
        return [s for s, _ in self.aktiv_sig]

    def cache_leeren(self):
        """Wirft alle gerade nicht aktiven LoRAs aus dem Cache (Speicher fuer den VAE-Decoder); liefert die Anzahl."""
        aktiv = {s for s, _ in (self.aktiv_sig or ())}
        weg = [s for s in self.cache if s not in aktiv]
        for s in weg:
            del self.cache[s]
        return len(weg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wid", type=int, required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    with open(a.config, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    srv = Server(a.server, os.environ["FT_API_INTERNAL_TOKEN"], a.wid)
    praezision = cfg.get("precision", "mixed")
    global QUALITY_FP16_ANTEIL, LORA_HOOK, QK_ROPE_AN, LN_MOD_AN
    global HADAMARD_AN
    HADAMARD_AN = bool(cfg.get("hadamard", True))
    os.environ["FT_HADAMARD"] = "1" if HADAMARD_AN else "0"  # fuer die Pipeline-Prozesse (api\pipelines.py)
    QUALITY_FP16_ANTEIL = float(cfg.get("quality_fp16_share", QUALITY_FP16_ANTEIL))
    LORA_HOOK = cfg.get("lora_hook", LORA_HOOK)
    if LORA_HOOK not in ("merge", "neu", "alt"):
        raise SystemExit(f"Config lora_hook: unbekannter Wert {LORA_HOOK!r} (merge, neu oder alt)")
    log(f"LoRA-Rechnung: {LORA_HOOK} (Stufe hd: alt, ohne qk_rope/ln_mod - bitgleich zum main-Branch)")
    if not cfg.get("qk_rope", True):
        QK_ROPE_AN = False
        qk_rope_setzen(False)
    log(f"QK-Norm + RoPE: {'ein Kernel' if flux2_models.FT_QK_ROPE else 'PyTorch'}")
    if not cfg.get("gate_res", True):
        gate_res_setzen(False)
    log(f"Dequant + Gate + Residual: {'ein Kernel' if flux2_models.FT_GATE_RES else 'PyTorch'}")
    if not cfg.get("swiglu", True):
        swiglu_setzen(False)
    if not cfg.get("ln_mod", True):
        LN_MOD_AN = False
        ln_mod_setzen(False)
    log(f"LayerNorm + Modulation + Quant: {'ein Kernel' if flux2_models.FT_LN_MOD else 'PyTorch'}")
    log(f"SwiGLU + Quant: {'ein Kernel' if flux2_models.FT_SWIGLU_RES and flux2_models.FT_GATE_RES else 'PyTorch'}")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # Obergrenze fuer PyTorch knapp unter dem echten Grafikspeicher: Ohne sie lagert der AMD-Treiber bei vollem VRAM
    # in den Arbeitsspeicher aus (RAM/Auslagerungsdatei laufen voll, System kaum bedienbar, Ergebnis NaN; gesehen
    # 28.11.2026 mit fp32 + Referenzbild). Mit Grenze gibt es einen sauberen OutOfMemoryError.
    vram_gesamt = torch.cuda.get_device_properties(device).total_memory
    vram_grenze = vram_gesamt - float(cfg.get("vram_reserve_gb", 2.0)) * 2**30
    torch.cuda.set_per_process_memory_fraction(max(0.5, vram_grenze / vram_gesamt), device)
    from flash_gfx906 import pruefe_geraet

    bus = pruefe_geraet(device)
    rocblas_ohne_atomics()
    name = torch.cuda.get_device_name(device)
    log(f"Worker {a.wid}: {name}, PCI-Bus {bus}, Praezision {praezision}, "
        f"VRAM-Grenze fuer PyTorch {vram_grenze / 2**30:.1f} von {vram_gesamt / 2**30:.1f} GiB, "
        f"Flash-Kernel D=128: {os.environ.get('FT_FLASH_AVANTI128', 'alt')} (je Auftrag umschaltbar: flash)")
    srv.post("register", {"state": "loading", "info": {"gpu": name, "pci_bus": bus, "pid": os.getpid()}})

    dit_dtype = torch.float32  # mixed und fp32: Gewichte fp32 (mixed rechnet die Matmuls per Autocast in fp16)
    lora_dtype = torch.float16 if praezision == "mixed" else torch.float32
    # DiT-Varianten (seit 01.12.2026): Standard aus der Config, Alternativen (z. B. distilled "klein-4b") vom Server
    # in FT_DIT_ALTERNATIVEN. Eine Alternative wird bei Bedarf STATT des geladenen DiT geladen (nie beide zugleich);
    # Text-Encoder und VAE sind bei FLUX.2-klein-4B base und distilled gleich und bleiben.
    # Seit 08.12.2026: Pfade aus api\modelle.py (Config-Block "model" oder Modellkatalog); fehlt FLUX.2 4B, startet
    # der Worker trotzdem und rechnet die anderen Modelle (api\pipelines.py).
    try:
        m = modelle.flux2_pfade(cfg)
        flux2_fehlt = None
    except modelle.ModellFehlt as e:
        m, flux2_fehlt = {"model_version": "klein-base-4b", "alternativen": {}}, str(e)
        log(f"FLUX.2 klein 4B nicht vorhanden - nur andere Modelle: {e}")
    dit_pfade = {**({m["model_version"]: m["dit"]} if "dit" in m else {}), **m["alternativen"],
                 **json.loads(os.environ.get("FT_DIT_ALTERNATIVEN", "{}"))}

    def lade_dit(version):
        info_v = flux2_utils.FLUX2_MODEL_INFO[version]
        modell_v = flux2_utils.load_flow_model(device, info_v, dit_pfade[version], "torch", False, device, dit_dtype)
        modell_v.to(device).eval().requires_grad_(False)
        torch.cuda.empty_cache()
        if praezision == "mixed":
            # Turbo "voll" vorbereiten: int8-Gewichte je Ausgangskanal (aus fp32), danach Linear-Gewichte der Bloecke
            # in fp16 ablegen. Unter autocast fp16 ist das pixelgleich (geprueft 29.11.2026) und spart ~7,7 GB.
            t1 = time.time()
            if cfg.get("w8a8", True):
                # Hadamard-Rotation (seit 09.12.2026 Standard, Config "hadamard"): int8-Gewichte je 128 Eingaenge
                # rotiert, Aktivierungen im Quant-Kernel ebenso (scripts\w8a8.py) - speed/superspeed +3,8/+4,6 dB zu Gold
                had = HADAMARD_AN
                n_w8 = w8a8.einbauen(modell_v, danach_fp16=True, had=had)
                n_had = sum(1 for m in modell_v.modules() if getattr(m, "_had", False))
                # eigener int8-GEMM (seit 12.12.2026, scripts\w8a8_gemm.py): int8-Saetze als Paneele, Rueckskalierung
                # und Gate + Residual im Epilog - bitgleich zu rocBLAS, 3-7 % je Durchlauf; FT_W8_PANEELE=0 schaltet ab
                n_pan = w8a8.paneele_einbauen(modell_v)
                log(f"W8A8 (Turbo voll) vorbereitet: {n_w8} Linear-Schichten int8, davon {n_had} Hadamard-rotiert, "
                    f"{n_pan} ueber den eigenen GEMM, Gewichte fp16 ({time.time() - t1:.1f} s)")
                # SmoothQuant-Satz fuer speed/superspeed (+3,4 GB) nur bei Bedarf: erzeuge() legt ihn beim ersten
                # solchen Auftrag an (~1 s, pixelgleich) und gibt ihn bei anderen Auftraegen und vor grossen
                # VAE-Decodes wieder frei. Hier nur die Kalibrierdatei pruefen.
                global SMOOTHQUANT_PFAD
                w8a8.GLATT_SCHICHTEN = 0
                SMOOTHQUANT_PFAD = None
                kal = cfg.get("smoothquant", False)  # seit 05.12.2026 Standard aus (MESSWERTE.md 4.7)
                if kal is True:
                    kal = SMOOTHQUANT_STANDARD
                if kal and n_had:
                    log("SmoothQuant entfaellt: die Hadamard-Rotation ersetzt die Glaettung (Config hadamard false fuer SmoothQuant)")
                    kal = None
                if not kal:
                    log("SmoothQuant aus (Standard): speed = v7 + W8A8, superspeed = v7 voll")
                else:
                    kal = kal if os.path.isabs(kal) else os.path.join(os.path.dirname(os.path.abspath(__file__)), kal)
                    if os.path.exists(kal):
                        SMOOTHQUANT_PFAD = kal
                        log(f"SmoothQuant bereit (bei Bedarf): {os.path.basename(kal)}")
                    else:
                        log(f"SmoothQuant-Kalibrierung fehlt ({kal}) - speed/superspeed rechnen ohne Glaettung")
            else:
                log(f"Linear-Gewichte fp16: {w8a8.gewichte_fp16(modell_v)} Schichten (W8A8 abgeschaltet)")
        return modell_v, info_v, LoraSchalter(modell_v, lora_dtype, device, int(cfg.get("lora_cache_per_worker", 2)),
                                              dit_pfade[version])

    F = {}  # FLUX.2-Ressourcen auf der Karte; leer, solange ein anderes Modell die Karte hat (api\pipelines.py)

    def flux2_laden(version):
        if flux2_fehlt:
            raise modelle.ModellFehlt("flux2-klein-base-4b", "flux2-klein-base-4b")
        t0 = time.time()
        info0 = flux2_utils.FLUX2_MODEL_INFO[m["model_version"]]
        te = flux2_utils.load_text_embedder(info0, m["text_encoder"], dtype=torch.bfloat16, device=device,
                                            disable_mmap=True)
        te.eval()
        ae0 = flux2_utils.load_ae(m["vae"], dtype=torch.float32, device=device, disable_mmap=True)
        ae0.eval()
        F["te"], F["ae"] = te, vae_schnell.Vae(ae0)  # fp32 + fp16-Decoder, Shift-Faltung, Attention in Bloecken
        try:
            F["modell"], F["info"], F["schalter"] = lade_dit(version)
        except BaseException:
            del te, ae0
            flux2_freigeben()  # never leave a half-loaded FLUX.2 behind
            raise
        F["version"] = version
        log(f"FLUX.2 geladen ({version}) in {time.time() - t0:.0f} s, belegt "
            f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB")

    def flux2_freigeben():
        if F:
            F.clear()
            kodiere.__dict__.pop("text_embedder", None)  # the emergency path holds the text encoder (~8 GB)
            gc.collect()
            torch.cuda.empty_cache()
            log(f"FLUX.2 freigegeben, belegt {torch.cuda.memory_allocated(device) / 2**30:.1f} GB")

    text_cache = OrderedDict()

    def kodiere(prompt):
        if prompt in text_cache:
            text_cache.move_to_end(prompt)
            return text_cache[prompt]
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            v = F["te"]([prompt]).cpu()
        text_cache[prompt] = v
        while len(text_cache) > 32:
            text_cache.popitem(last=False)
        return v

    belegt = 0.0
    karte_nr = os.environ.get("HIP_VISIBLE_DEVICES", str(a.wid))
    start = residenz(a.config)["startup"].get(karte_nr, "flux2")   # "flux2": the "model" block, as before 13.12.2026
    start_version = m["model_version"] if start == "flux2" else FLUX2_START.get(start)
    if start_version and start_version not in dit_pfade:
        log(f"Startmodell {start} ist nicht eingerichtet - lade {m['model_version']}")
        start_version = m["model_version"]
    if start == "none":
        log("Startmodell: keins (Modelle werden beim ersten Auftrag geladen)")
    elif start in VORLADBAR:
        srv.post("register", {"state": "warmup", "info": {"gpu": name, "pci_bus": bus, "pid": os.getpid()}})
        t0 = time.time()
        vram = pipeline_vorladen(start, a.wid)
        if vram is not None:
            belegt = vram   # reported by the pipeline process (ZLUDA's mem_get_info only sees this process)
            log(f"Startmodell {start} geladen und aufgewaermt in {time.time() - t0:.0f} s, belegt {belegt:.1f} GB")
    elif start_version and not flux2_fehlt:
        flux2_laden(start_version)
        kodiere.text_embedder = F["te"]  # fuer den Notfallweg beim Dekodieren (Auslagern bei Speichermangel)
        belegt = torch.cuda.memory_allocated(device) / 2**30
        # Aufwaermen: ein Mini-Bild (256 px, 2 Schritte, mit Referenzbild) vor "ready". Fehlen Kernel im ZLUDA-Cache,
        # werden sie jetzt uebersetzt (kann beim ersten Mal >10 min dauern) und nicht mitten in einem Auftrag.
        srv.post("register", {"state": "warmup", "info": {"gpu": name, "pci_bus": bus, "pid": os.getpid()}})
        t0 = time.time()
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        ref = os.path.join(log_dir, f"warmup_ref_{a.wid}.png")
        Image.new("RGB", (256, 256), (255, 0, 255)).save(ref)
        probe = {"task_id": "warmup", "prompt": "warmup", "negative_prompt": "", "seed": 0, "width": 256, "height": 256,
                 "steps": 2, "guidance": 5.0, "loras": [], "ref_images": [ref],
                 "out_path": os.path.join(log_dir, f"warmup_{a.wid}.png"), "meta": {}}
        erzeuge(probe, srv, F["schalter"], kodiere, F["ae"], F["modell"], F["info"], device, praezision, melden=False)
        log(f"Aufgewaermt in {time.time() - t0:.0f} s")

    srv.post("register", {"state": "ready", "info": {"gpu": name, "pci_bus": bus, "pid": os.getpid(),
                                                      "vram_used_gb": round(belegt, 1), "precision": praezision,
                                                      "flux2_missing": flux2_fehlt}})

    def arbeite(auftrag):
        tid = auftrag["task_id"]
        wunsch = auftrag.get("model") or m["model_version"]
        try:
            if wunsch in PIPELINE_MODELLE:
                # anderes Modell: Karte ganz frei machen, eigener Prozess (api\pipelines.py), FLUX.2 spaeter neu laden
                flux2_freigeben()
                ergebnis = pipeline_lauf(auftrag, srv)
                srv.post("done", {"task_id": tid, **ergebnis})
                return
            if wunsch not in dit_pfade:
                raise RuntimeError(f"Model {wunsch!r} is not set up in the worker" if not flux2_fehlt
                                   else flux2_fehlt)
            pipeline_stoppen()  # FLUX.2 job: an open pipeline process gives the card back first
            if not F:
                srv.post("progress", {"task_id": tid, "step": 0, "total": auftrag.get("steps", 0), "phase": "model"},
                         timeout=10)
                flux2_laden(wunsch)
                kodiere.text_embedder = F["te"]
            elif wunsch != F["version"]:
                # DiT tauschen: erst das alte freigeben (LoRA-Hooks und int8-Gewichte haengen am Modell), dann laden
                t1 = time.time()
                log(f"Wechsle DiT {F['version']} -> {wunsch} ({dit_pfade[wunsch]})")
                srv.post("progress", {"task_id": tid, "step": 0, "total": auftrag.get("steps", 0), "phase": "model"},
                         timeout=10)
                F["modell"] = F["schalter"] = None
                gc.collect()
                torch.cuda.empty_cache()
                F["modell"], F["info"], F["schalter"] = lade_dit(wunsch)
                F["version"] = wunsch
                log(f"DiT gewechselt auf {wunsch} in {time.time() - t1:.0f} s, belegt "
                    f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB")
            auftrag["dit_version"] = F["version"]
            ergebnis = erzeuge_mit_reserve(auftrag, srv, F["schalter"], kodiere, F["ae"], F["modell"], F["info"],
                                           device, praezision)
            srv.post("done", {"task_id": tid, **ergebnis})
        except Abbruch:
            log(f"Auftrag {tid} abgebrochen")
            srv.post("failed", {"task_id": tid, "error": "cancelled", "cancelled": True})
        except Exception as e:  # noqa: BLE001 - Fehler an den Server melden, Worker laeuft weiter
            tb = traceback.format_exc()
            log(f"Fehler bei {tid}:\n{tb}")
            srv.post("failed", {"task_id": tid, "error": str(e) if isinstance(e, modelle.ModellFehlt)
                                else f"{type(e).__name__}: {e}"})
            if isinstance(e, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            if "HIP" in str(e) or "CUDA error" in str(e):
                log("GPU-Fehler - Worker beendet sich, der Server startet ihn neu")
                sys.exit(3)


    weg_seit = None
    aktiv_seit = time.time()   # last end of a job (idle timeout)

    def entladen(grund):
        if F or PP:
            log(f"Karte freigegeben ({grund}): {F.get('version') or PP.get('model')}")
            flux2_freigeben()
            pipeline_stoppen()

    while True:
        res = residenz(a.config)
        if res["idle_unload_s"] and (F or PP) and time.time() - aktiv_seit > res["idle_unload_s"]:
            entladen(f"{res['idle_unload_s']:.0f} s ohne Auftrag")
        geladen = F.get("version") or PP.get("model")
        try:
            antw = srv.post("next", {"lora_cache": F["schalter"].cache_sigs() if F else [], "dit": geladen,
                                     "lora_aktiv": F["schalter"].gemergte_sigs() if F else None,
                                     "card_free": not F and not PP}, timeout=60)
            weg_seit = None
        except requests.RequestException as e:
            weg_seit = weg_seit or time.time()
            if time.time() - weg_seit > 120:
                log("Server seit 2 min nicht erreichbar - Worker beendet sich")
                return
            log("Server nicht erreichbar:", e)
            time.sleep(3)
            continue
        if antw.get("shutdown"):
            log("Beenden auf Anweisung des Servers")
            pipeline_stoppen()
            return
        if antw.get("release"):  # another worker borrows this card for a two-card job
            log("Card lent to a two-card job: freeing everything on it")
            flux2_freigeben()
            pipeline_stoppen()
            continue
        auftrag = antw.get("task")
        if not auftrag:
            continue
        try:
            arbeite(auftrag)
        finally:
            aktiv_seit = time.time()
            # keep_loaded off: free the card after every image/video/3D job; chat models stay (else every message
            # would load the model again) until the idle timeout
            if not residenz(a.config)["keep_loaded"] and auftrag.get("kind") != "text":
                entladen("keep_loaded aus")


# --- models on the card (since 13.12.2026): settings "model_residency" in config.json -------------------------------
# Read again whenever config.json changes (Settings tab: Save), so keep_loaded and idle_unload_s apply without a
# restart; "startup" applies at the next worker start.
VORLADBAR = {"flux2-klein-9b": "image", "flux3-image-klein": "image", "ideogram-4.6-dev": "image",
             "flung-8b": "text", "zaya1.5-8b": "text", "grog3d": "3d", "flito": "3d", "trellis2": "3d",
             "moss-sfx": "audio", "ace-step": "music", "qwen3-tts": "speech"}   # resident pipeline models (preloadable)
FLUX2_START = {"flux2-klein-base-4b": "klein-base-4b", "flux2-klein-4b": "klein-4b"}
_RESIDENZ = {"mtime": None, "wert": {}}


def residenz(cfg_pfad):
    """{"keep_loaded": bool, "idle_unload_s": float, "startup": {card: model}} from config.json (cached by mtime)."""
    try:
        mt = os.path.getmtime(cfg_pfad)
        if mt != _RESIDENZ["mtime"]:
            with open(cfg_pfad, encoding="utf-8-sig") as f:
                r = json.load(f).get("model_residency") or {}
            _RESIDENZ["wert"] = {"keep_loaded": bool(r.get("keep_loaded", True)),
                                 "idle_unload_s": max(0.0, float(r.get("idle_unload_s") or 0)),
                                 "startup": {str(k): str(v) for k, v in (r.get("startup") or {}).items()}}
            _RESIDENZ["mtime"] = mt
    except (OSError, ValueError, TypeError) as e:
        log(f"model_residency in config.json nicht lesbar ({e}) - Standard: geladen lassen, kein Leerlauf-Entladen")
        _RESIDENZ["wert"] = {"keep_loaded": True, "idle_unload_s": 0.0, "startup": {}}
        _RESIDENZ["mtime"] = None
    return _RESIDENZ["wert"]


def pipeline_vorladen(mid, wid, max_s=1800):
    """Loads a resident pipeline model at worker start: starts its process and runs a tiny job (image 256 px,
    2 steps; chat 1 token) whose result is discarded. Nothing goes to the server. Returns the VRAM (GB) the
    pipeline process holds, or None on failure."""
    import queue

    if PP.get("model") != mid:
        pipeline_stoppen()
        _pipeline_starten(mid)
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    if VORLADBAR[mid] == "3d":   # Grog3D: starts its resident process; FLiTo, TRELLIS.2: load their models
        t = {"task_id": "vorladen", "model": mid, "kind": "3d", "meta": {}}
    elif VORLADBAR[mid] == "text":
        t = {"task_id": "vorladen", "model": mid, "kind": "text", "messages": [{"role": "user", "content": "Hi"}],
             "max_tokens": 1, "steps": 1, "stage": "speed", "meta": {}}
    elif VORLADBAR[mid] == "audio":   # 1 s, 2 steps: loads text encoder, DiT (int8) and VAE, compiles the kernels
        t = {"task_id": "vorladen", "model": mid, "kind": "audio", "prompt": "warmup", "negative_prompt": "",
             "seed": 0, "seconds": 1.0, "steps": 2, "guidance": 4.0, "turbo": "speed",
             "out_path": os.path.join(log_dir, f"vorladen_{wid}.wav"), "meta": {}}
    elif VORLADBAR[mid] == "music":   # 10 s with planner: loads planner, text encoder, XL DiT and VAE
        t = {"task_id": "vorladen", "model": mid, "kind": "music", "prompt": "warmup", "lyrics": "[Instrumental]",
             "language": "unknown", "seed": 0, "seconds": 10.0, "steps": 8, "guidance": 1.0, "turbo": "speed",
             "planner": True, "normalize": True, "out_path": os.path.join(log_dir, f"vorladen_{wid}.wav"), "meta": {}}
    elif VORLADBAR[mid] == "speech":   # voice design: loads that checkpoint and builds the decode kernels
        t = {"task_id": "vorladen", "model": mid, "kind": "speech", "prompt": "Hello.", "mode": "design",
             "voice": "A calm, friendly voice.", "language": "english", "seed": 0, "steps": 1, "guidance": 1.0,
             "turbo": "speed", "max_seconds": 2.0, "out_path": os.path.join(log_dir, f"vorladen_{wid}.wav"), "meta": {}}
    else:
        t = {"task_id": "vorladen", "model": mid, "kind": "image", "prompt": "warmup", "negative_prompt": "",
             "seed": 0, "width": 256, "height": 256, "steps": 2, "guidance": 1.0, "turbo": "speed",
             "ref_images": [], "out_path": os.path.join(log_dir, f"vorladen_{wid}.png"), "meta": {}}
    proc, zeilen = PP["proc"], PP["zeilen"]
    try:
        proc.stdin.write(json.dumps(t, ensure_ascii=True) + "\n")
        proc.stdin.flush()
    except OSError as e:
        log(f"Vorladen {mid}: Prozess nicht erreichbar ({e})")
        PP.clear()
        return None
    ende = time.time() + max_s
    while time.time() < ende:
        try:
            z = zeilen.get(timeout=30)
        except queue.Empty:
            continue
        if z is None:
            log(f"Vorladen {mid}: Prozess beendet sich ohne Ergebnis")
            PP.clear()
            return None
        if not z.strip().startswith("{"):
            if z.strip():
                log("pipeline:", z.rstrip())
            continue
        try:
            ev = json.loads(z)
        except ValueError:
            continue
        if ev.get("task_id") != "vorladen":
            continue
        if ev.get("event") == "done":
            return float((ev.get("meta") or {}).get("vram_gb") or 0.0)
        if ev.get("event") == "error":
            log(f"Vorladen {mid} fehlgeschlagen: {ev.get('message')}")
            return None
    log(f"Vorladen {mid}: keine Antwort nach {max_s} s - Prozess beendet")
    pipeline_stoppen()
    return None


PIPELINE_MODELLE = ("flux2-klein-9b", "flux3-image-klein", "ideogram-4.6-dev", "wan22-ti2v-5b", "longcat-avatar-1.6",
                    "flung-8b", "zaya1.5-8b", "grog3d", "moss-sfx", "ace-step", "qwen3-tts", "flito",
                    "trellis2")
PP = {}  # running pipeline process of this worker: {"model", "proc", "zeilen"}


def pipeline_stoppen():
    """Ends the pipeline process (frees the card for FLUX.2 or another model)."""
    import subprocess

    proc = PP.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.stdin.write("ende\n")
            proc.stdin.flush()
            proc.wait(30)
        except Exception:  # noqa: BLE001
            pass
        if proc.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        log(f"Pipeline-Prozess {PP.get('model')} beendet")
    PP.clear()


def _pipeline_python(mid):
    """FLiTo runs with the Python of the Grog3D venv (venv-zluda plus scipy, numpy 2 and fast-simplification, see
    pyvenv/.pth there): the PBR mesh simplifies with fast-simplification and the colours use scipy's KD-tree. Without
    that venv it runs here too (own stand-ins for scipy, PBR meshes unsimplified). TRELLIS.2 needs that venv (trimesh,
    xatlas, scipy, fast-simplification for mesh clean-up and UVs); pipelines.trellis2 says so if it is missing."""
    if mid in ("flito", "trellis2"):
        try:
            py = os.path.join(modelle.pfade("grog3d")["grog3d"], "venv", "Scripts", "python.exe")
        except Exception:  # noqa: BLE001  (Grog3D not set up)
            py = None
        if py and os.path.exists(py):
            return py
    return sys.executable


def _pipeline_starten(mid):
    import queue
    import subprocess
    import threading

    zluda = os.path.join(_WURZEL, "zluda", "zluda.exe")
    cmd = ([zluda, "--"] if os.environ.get("FT_ZLUDA") and os.path.exists(zluda) else []) + \
          [_pipeline_python(mid), os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipelines.py"), "--dienst"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
                            encoding="utf-8", errors="replace",  # a stray byte must never kill the reader
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    zeilen = queue.Queue()

    def lesen():
        for z in proc.stdout:
            zeilen.put(z)
        zeilen.put(None)

    threading.Thread(target=lesen, daemon=True).start()
    PP.update(model=mid, proc=proc, zeilen=zeilen)
    log(f"Pipeline-Prozess fuer {mid} gestartet (PID {proc.pid}); er bleibt fuer weitere Auftraege geladen")


def _partner_starten(auftrag):
    """Two-card job: partner process (api\\pipelines.py --partner) on the lent card. The connection key goes to the
    partner by environment and to the main process over its stdin pipe, never to disk."""
    import secrets
    import socket
    import subprocess

    gpu, tid = auftrag["partner_gpu"], auftrag["task_id"]
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    schluessel = secrets.token_hex(32)
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    jobdatei = os.path.join(log_dir, f"partner_{tid}.json")
    with open(jobdatei, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in auftrag.items() if k != "partner"} | {"partner": {"port": port, "rang": 1}}, f)
    logpfad = os.path.join(log_dir, f"partner_gpu{gpu}.log")
    logf = open(logpfad, "w", encoding="utf-8")
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu), FT_PARTNER_KEY=schluessel)
    if "CUDA_VISIBLE_DEVICES" in env:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    zluda = os.path.join(_WURZEL, "zluda", "zluda.exe")
    cmd = ([zluda, "--"] if os.environ.get("FT_ZLUDA") and os.path.exists(zluda) else []) + \
          [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipelines.py"), "--partner",
           jobdatei]
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    auftrag["partner"] = {"port": port, "key": schluessel, "rang": 0}
    log(f"Partner process on GPU {gpu} started (PID {proc.pid}, log {os.path.basename(logpfad)})")
    return {"proc": proc, "log": logf, "logpfad": logpfad, "jobdatei": jobdatei}


def _partner_ende(partner, warten_s=60):
    import subprocess

    proc = partner["proc"]
    try:
        proc.wait(warten_s)
    except Exception:  # noqa: BLE001
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        log("Partner process did not end by itself - stopped")
    partner["log"].close()
    try:
        os.remove(partner["jobdatei"])
    except OSError:
        pass


def _log_ende(pfad, zeilen=6):
    try:
        with open(pfad, encoding="utf-8", errors="replace") as f:
            rest = [z.rstrip() for z in f.readlines() if z.strip() and "Compilation is in progress" not in z]
        return " | ".join(rest[-zeilen:])
    except OSError:
        return ""


def pipeline_lauf(auftrag, srv):
    """Runs a job of another model in the pipeline process of this card (api\\pipelines.py --dienst). The process
    stays alive for further jobs of the same model, so their models stay loaded. Progress goes to the server at least
    every 30 s (long video sections must not look like a hang); cancelling ends the process. A two-card job
    ("partner_gpu") also starts a partner process on the lent card (see _partner_starten)."""
    tid, mid = auftrag["task_id"], auftrag["model"]
    if PP.get("model") != mid or PP["proc"].poll() is not None:
        pipeline_stoppen()
        _pipeline_starten(mid)
    if auftrag.get("partner_gpu") is None:
        return _pipeline_lauf(auftrag, srv, None)
    partner = _partner_starten(auftrag)
    ok = False
    try:
        ergebnis = _pipeline_lauf(auftrag, srv, partner)
        ok = True
        return ergebnis
    finally:
        _partner_ende(partner, 60 if ok else 5)
        if mid == "longcat-avatar-1.6":
            pipeline_stoppen()  # context parallel replaced torch.distributed in that process: start clean next time


def _pipeline_lauf(auftrag, srv, partner):
    import queue
    import subprocess

    tid = auftrag["task_id"]
    proc, zeilen = PP["proc"], PP["zeilen"]
    try:
        proc.stdin.write(json.dumps(auftrag, ensure_ascii=True) + "\n")  # ASCII: independent of code pages
        proc.stdin.flush()
    except OSError as e:
        PP.clear()
        raise RuntimeError(f"The model process is not reachable ({e}).") from e
    letzte = {"step": 0, "total": auftrag.get("steps", 0), "phase": "prepare"}
    text = auftrag.get("kind") == "text"
    abbruch_seit = None  # text jobs stop softly ("abbruch <id>"), the model stays loaded
    while True:
        try:
            z = zeilen.get(timeout=30)
        except queue.Empty:
            z = ""
        if z is None:
            code = proc.wait()
            PP.clear()
            raise RuntimeError(f"The model process ended without a result (exit code {code}); see the worker log.")
        ev = None
        if z.strip().startswith("{"):
            try:
                ev = json.loads(z)
            except ValueError:
                ev = None
        elif z.strip():
            log("pipeline:", z.rstrip())
        if ev and ev.get("task_id") == tid:
            if ev.get("event") == "progress":
                letzte = {k: ev[k] for k in ("step", "total", "phase")}
            elif ev.get("event") in ("partial", "vorschau"):  # chat: finished block / denoising preview
                if ev["event"] == "partial":
                    daten = {"text": ev.get("text", ""), "tokens": ev.get("tokens")}
                    if ev.get("reasoning"):  # ZAYA with thinking: new reasoning text
                        daten["reasoning"] = ev["reasoning"]
                else:
                    daten = {"vorschau": ev.get("text", ""), "step": ev.get("step"), "total": ev.get("total")}
                antw = srv.post("partial", {"task_id": tid, **daten}, timeout=10) or {}
                if antw.get("cancel") and text and abbruch_seit is None:
                    proc.stdin.write(f"abbruch {tid}\n")
                    proc.stdin.flush()
                    abbruch_seit = time.time()
                continue
            elif ev.get("event") == "done":
                return {"meta": ev.get("meta", {})}
            elif ev.get("event") == "error":
                if abbruch_seit is not None:
                    raise Abbruch()
                raise RuntimeError(ev.get("message", "error"))
        if partner and partner["proc"].poll() not in (None, 0):  # second card failed: stop the main side too
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            PP.clear()
            raise RuntimeError(f"The process on the second card failed (exit code {partner['proc'].returncode}): "
                               + _log_ende(partner["logpfad"]))
        antw = srv.post("progress", {"task_id": tid, **letzte}, timeout=10) or {}
        if antw.get("cancel") and text and (abbruch_seit is None or time.time() - abbruch_seit < 30):
            if abbruch_seit is None:
                proc.stdin.write(f"abbruch {tid}\n")
                proc.stdin.flush()
                abbruch_seit = time.time()
            continue
        if antw.get("cancel"):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            if partner:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(partner["proc"].pid)], capture_output=True)
            PP.clear()
            raise Abbruch()


def ref_grenze(pfad, max_px, standard):
    """Size of a reference image for FLUX.2 (since 09.12.2026): above max_px pixels it is scaled down to about max_px,
    keeping the aspect ratio, in multiples of 16 (as diffusers Flux2Pipeline does at 1024x1024). Each reference adds as
    many tokens as it has 16x16 patches, so a 3-megapixel photo made a 1024 px job about 4x slower. Within the limit
    (or max_px 0) the musubi limits apply as before, so smaller references give the same images as before."""
    if not max_px:
        return standard
    with Image.open(pfad) as im:
        w, h = im.size
    if w * h <= max_px:
        return standard
    s = (max_px / (w * h)) ** 0.5
    return max(16, int(w * s) // 16 * 16), max(16, int(h * s) // 16 * 16)


def negativ_prompt(t):
    """Negativ-Prompt des Auftrags. Der Server setzt ihn immer (Standard "" wie diffusers Flux2KleinPipeline);
    fehlt er trotzdem, gilt ebenfalls ""."""
    n = t.get("negative_prompt")
    return "" if n is None else n


def vae_kacheln(ae, latent, device, kachel=64, rand=16):
    """VAE-Decode in ueberlappenden Kacheln (Notfallweg fuer grosse Bilder, z. B. 2048 px: am Stueck braeuchte der
    Decoder ~36 GB). latent [1, 128, H, W] gepackt, eine Zelle = 16 px. Kacheln von hoechstens `kachel` Zellen
    (64 = 1024 px, passt sicher), Ueberlappung mindestens `rand` Zellen, dort linear ueberblendet. Liefert
    (Bild [3, 16H, 16W] float auf der CPU, Anzahl Kacheln)."""
    _, _, hz, bz = latent.shape

    def starts(n):
        if n <= kachel:
            return [0], n
        anz = -(-(n - rand) // (kachel - rand))
        return [round(i * (n - kachel) / (anz - 1)) for i in range(anz)], kachel

    ys, kh = starts(hz)
    xs, kb = starts(bz)
    aus = torch.zeros(3, hz * 16, bz * 16)
    summe = torch.zeros(1, hz * 16, bz * 16)

    def rampe(laenge, vorn, hinten, ueb_vorn, ueb_hinten):
        r = torch.ones(laenge)
        if vorn:
            n = ueb_vorn * 16
            r[:n] = (torch.arange(n) + 0.5) / n
        if hinten:
            n = ueb_hinten * 16
            r[laenge - n:] = torch.minimum(r[laenge - n:], ((torch.arange(n) + 0.5) / n).flip(0))
        return r

    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            with torch.no_grad():
                px = ae.decode(latent[:, :, y:y + kh, x:x + kb].to(device, ae.dtype))[0].float().cpu()
            ry = rampe(kh * 16, i > 0, i < len(ys) - 1, (ys[i - 1] + kh - y) if i > 0 else 0,
                       (y + kh - ys[i + 1]) if i < len(ys) - 1 else 0)
            rx = rampe(kb * 16, j > 0, j < len(xs) - 1, (xs[j - 1] + kb - x) if j > 0 else 0,
                       (x + kb - xs[j + 1]) if j < len(xs) - 1 else 0)
            m = ry[:, None] * rx[None, :]
            aus[:, y * 16:(y + kh) * 16, x * 16:(x + kb) * 16] += px * m
            summe[:, y * 16:(y + kh) * 16, x * 16:(x + kb) * 16] += m
            del px
            torch.cuda.empty_cache()
    return aus / summe, len(ys) * len(xs)


def erzeuge_mit_reserve(t, srv, schalter, kodiere, ae, modell, info, device, praezision):
    """Wie erzeuge(). Reicht der Grafikspeicher nicht (z. B. fp32 mit Referenzbild bei 1024 px), wird der Auftrag
    einmal mit ausgelagertem Text-Encoder (~8 GB) wiederholt. Die Prompts sind dann schon kodiert (Text-Cache),
    die Rechnung bleibt gleich, also auch das Bild."""
    meldung = None
    try:
        return erzeuge(t, srv, schalter, kodiere, ae, modell, info, device, praezision)
    except torch.cuda.OutOfMemoryError as e:
        meldung = str(e).splitlines()[0][:160]
    # zweiter Versuch ausserhalb des except-Blocks: der Traceback haelt sonst die Zwischenwerte im Speicher
    gc.collect()  # Reste des ersten Versuchs (Referenzzyklen ueber den Traceback) wirklich freigeben
    te = getattr(kodiere, "text_embedder", None)
    if te is None or not next(te.parameters()).is_cuda:
        raise torch.cuda.OutOfMemoryError(meldung)
    torch.cuda.empty_cache()
    kodiere(t["prompt"])  # sicherstellen, dass beide Prompts im Text-Cache liegen
    if not info.guidance_distilled:
        kodiere(negativ_prompt(t))
    weg = schalter.cache_leeren()
    t0 = time.time()
    te.to("cpu")
    torch.cuda.empty_cache()
    log(f"Speicher reicht nicht ({meldung}) - {weg} LoRA(s) verworfen, Text-Encoder ausgelagert "
        f"({time.time() - t0:.1f} s), zweiter Versuch")
    try:
        return erzeuge(t, srv, schalter, kodiere, ae, modell, info, device, praezision)
    finally:
        t0 = time.time()
        te.to(device)
        torch.cuda.empty_cache()
        log(f"Text-Encoder wieder auf der Karte ({time.time() - t0:.1f} s)")


def erzeuge(t, srv, schalter, kodiere, ae, modell, info, device, praezision, melden=True):
    tid = t["task_id"]
    zeiten = {}
    t_start = time.time()

    def fortschritt(schritt, gesamt, phase):
        if not melden:
            return
        r = srv.post("progress", {"task_id": tid, "step": schritt, "total": gesamt, "phase": phase}, timeout=10)
        if r.get("cancel"):
            raise Abbruch()

    fortschritt(0, t["steps"], "prepare")
    # je Auftrag: Turbo true = int8-Q·K^T (scripts\flash_turbo.py); "w8a8" = Linear-Schichten int8 (scripts\w8a8.py);
    # "voll" = beides
    # Turbo-Stufen (seit 02.12.2026, STUFEN): hd / quality / speed / superspeed
    basis, glatt, fp16_schritte = turbo_stufe(t.get("turbo"), t["steps"])
    flash_gfx906.TURBO = basis is True or basis == "voll"
    w8a8.AKTIV = basis in ("w8a8", "voll")
    glatt = smoothquant_bereitstellen(modell, glatt and basis in ("w8a8", "voll") and praezision == "mixed")
    w8a8.GLATT = glatt
    if fp16_schritte:  # quality: die ersten Schritte ohne int8 (Komposition), Umschalten in der Schleife
        flash_gfx906.TURBO = w8a8.AKTIV = False
    # Attention-Kernel je Auftrag (seit 01.12.2026): "v7" (1,25x, Turbo-Kernel 1,3x; Bilder weichen im Detail ab)
    # oder der Standard aus der Config (flash_avanti128, ab Werk "v6"). Beide bleiben uebersetzt, Wechsel ~ms.
    flash_gfx906.waehle(t.get("flash") or os.environ.get("FT_FLASH_AVANTI128", "alt"))
    # Stufe hd (STUFEN_EXAKT): bitgleich zum main-Branch - LoRA-Hook "alt", qk_rope und ln_mod aus
    exakt = t.get("turbo") in STUFEN_EXAKT
    qk_rope_setzen(QK_ROPE_AN and not exakt)
    ln_mod_setzen(LN_MOD_AN and not exakt)
    schalter.setze(t["loras"], "alt" if exakt else LORA_HOOK)
    zeiten["lora_hook"] = schalter.aktiv_form if t["loras"] else None
    zeiten["lora_s"] = round(time.time() - t_start, 2)

    t0 = time.time()
    fortschritt(0, t["steps"], "text")
    ctx_vec = kodiere(t["prompt"])
    neg_vec = kodiere(negativ_prompt(t)) if not info.guidance_distilled else None
    zeiten["text_s"] = round(time.time() - t0, 2)
    fortschritt(0, t["steps"], "reference" if t.get("ref_images") else "denoise")

    # VAE-Modus je Auftrag (api\vae_schnell.py): "fp16" (Standard), "fp32" oder "alt" (Verhalten bis 30.11.2026)
    vae_modus = t.get("vae") or vae_schnell.STANDARD
    vae_schnell.setze(vae_modus)
    zeiten["vae"] = vae_modus

    # Referenzbilder (FLUX.2-Edit / ai-toolkit control_path): eigene Latent-Sequenz, kein img2img.
    # Kodiert wird immer in fp32; ausser bei "alt" mit Shift-Faltung (gleiche Rechnung, ohne 16-GiB-Grenze)
    t0 = time.time()
    ref_tokens = ref_ids = None
    if t.get("ref_images"):
        grenze = (1024, 1024) if len(t["ref_images"]) > 1 else (2024, 2024)
        max_px = int(t.get("ref_max_pixels") or 0)  # 0: musubi limits as before 09.12.2026
        latents = []
        with torch.no_grad():
            for pfad in t["ref_images"]:
                bild, _, _ = flux2_utils.preprocess_control_image(pfad, ref_grenze(pfad, max_px, grenze))
                latents.append(ae.ae32.encode(bild.to(device, dtype=torch.float32))[0].to(torch.bfloat16).cpu())
        ref_tokens, ref_ids = flux2_utils.pack_control_latent(latents)
        ref_tokens = ref_tokens.to(device, dtype=torch.float32)
        ref_ids = ref_ids.to(device)
    zeiten["ref_s"] = round(time.time() - t0, 2)

    h, w = t["height"], t["width"]
    ctx, ctx_ids = flux2_utils.prc_txt(ctx_vec.to(device, dtype=torch.float32))
    if neg_vec is not None:
        ctx_null, ctx_null_ids = flux2_utils.prc_txt(neg_vec.to(device, dtype=torch.float32))
    kurz = int(t.get("text_kurz", TEXT_KURZ) or 0)
    if kurz and hasattr(getattr(kodiere, "text_embedder", None), "tokenizer"):
        ctx, ctx_ids = text_kuerzen(ctx, ctx_ids, text_maske(kodiere.text_embedder, t["prompt"], kurz))
        if neg_vec is not None:
            ctx_null, ctx_null_ids = text_kuerzen(ctx_null, ctx_null_ids,
                                                  text_maske(kodiere.text_embedder, negativ_prompt(t), kurz))
        zeiten["text_token"] = [ctx.shape[1]] + ([ctx_null.shape[1]] if neg_vec is not None else [])
    elif t.get("text_null", TEXT_NULL) and hasattr(getattr(kodiere, "text_embedder", None), "tokenizer"):
        ctx = ctx.clone()
        ctx[:, ~text_maske(kodiere.text_embedder, t["prompt"]).to(device)] = 0
        if neg_vec is not None:
            ctx_null = ctx_null.clone()
            ctx_null[:, ~text_maske(kodiere.text_embedder, negativ_prompt(t)).to(device)] = 0
    g = torch.Generator(device="cpu")
    g.manual_seed(int(t["seed"]))
    rauschen = torch.randn(1, 128, h // 16, w // 16, dtype=torch.float32, generator=g, device="cpu").to(device)
    x, x_ids = flux2_utils.prc_img(rauschen)
    zeitplan = flux2_utils.get_schedule(t["steps"], x.shape[1], None)

    # Entrauschen: identisch zu flux2_utils.denoise_cfg / denoise, mit Fortschritt und Abbruch je Schritt
    t0 = time.time()
    n = len(zeitplan) - 1
    ref_n = int(t.get("ref_cache", REF_CACHE) or 0) if ref_tokens is not None else 0
    ref_ab = int(t.get("ref_cache_ab") or 0)  # Schritte davor immer voll (Cache erst ab diesem Schritt nutzen)
    rc = flux2_models.FtRefCache(ref_tokens.shape[1]) if ref_n > 0 else None

    def dit(x_in_, x_in_ids_, t_vec_, ctx_, ctx_ids_, g_, slot, modus):
        if rc is not None:
            rc.start(modus, slot)
        try:
            return modell(x=x_in_, x_ids=x_in_ids_, timesteps=t_vec_, ctx=ctx_, ctx_ids=ctx_ids_, guidance=g_)
        finally:
            if rc is not None:
                rc.ende()

    flux2_models.FT_REF = rc
    try:
        for i, (t_curr, t_prev) in enumerate(zip(zeitplan[:-1], zeitplan[1:])):
            if fp16_schritte and i == fp16_schritte:
                flash_gfx906.TURBO = basis is True or basis == "voll"
                w8a8.AKTIV = basis in ("w8a8", "voll")
            t_vec = torch.full((x.shape[0],), t_curr, dtype=x.dtype, device=x.device)
            x_in, x_in_ids = x, x_ids
            modus = None if rc is None else ("fuellen" if i < ref_ab or (i - ref_ab) % ref_n == 0 else "nutzen")
            if ref_tokens is not None and modus != "nutzen":
                x_in = torch.cat((x, ref_tokens), dim=1)
                x_in_ids = torch.cat((x_ids, ref_ids), dim=1)
            with torch.no_grad(), flux2_utils._ft_autocast(x):
                if info.guidance_distilled:
                    gvec = torch.full((x.shape[0],), t["guidance"], device=x.device, dtype=x.dtype)
                    pred = dit(x_in, x_in_ids, t_vec, ctx, ctx_ids, gvec, "c", modus)
                    pred = pred[:, : x.shape[1]]
                else:
                    p_c = dit(x_in, x_in_ids, t_vec, ctx, ctx_ids, None, "c", modus)
                    p_u = dit(x_in, x_in_ids, t_vec, ctx_null, ctx_null_ids, None, "u", modus)
                    p_c, p_u = p_c[:, : x.shape[1]], p_u[:, : x.shape[1]]
                    pred = p_u + t["guidance"] * (p_c - p_u)
            x = x + (t_prev - t_curr) * pred
            torch.cuda.synchronize(device)  # unter ZLUDA laeuft Python sonst allen Schritten voraus (Fortschritt/Abbruch)
            fortschritt(i + 1, n, "denoise")
        torch.cuda.synchronize(device)
    finally:
        flux2_models.FT_REF = None
    if rc is not None:
        zeiten["ref_cache"] = [ref_n, ref_ab, round(rc.bytes() / 2**30, 2)]  # Intervall, ab Schritt, Cache in GiB
        rc.kv.clear()  # vor dem VAE-Decode freigeben (~2,5 GB beim Aktions-Sheet)
    zeiten["denoise_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    latent = torch.cat(flux2_utils.scatter_ids(x, x_ids)).squeeze(2)
    if latent.ndim == 3:
        latent = latent.unsqueeze(0)
    # Modus "alt": Der Decoder braucht bei 1024 px kurzzeitig ~9 GB am Stueck (im2col der Faltung mit 256 Kanaelen bei
    # voller Aufloesung). Liegen zwei grosse LoRAs im Cache, reicht das sonst nicht (gesehen 28.11.2026). Mit der
    # Shift-Faltung ("fp16"/"fp32") sind es 2 bzw. 4 GB, 2048 px am Stueck 8 bzw. 16 GB. Die Notfallwege bleiben.
    if w8a8.GLATT_SCHICHTEN and (vae_modus != "fp16" or h * w > GLATT_FREI_AB_PIXEL):
        smoothquant_bereitstellen(modell, False)  # SmoothQuant-Satz (3,4 GB) vor grossem Decode freigeben
    ae_dec = ae.fuer(vae_modus)

    def dekodieren(a):
        try:
            with torch.no_grad():
                return a.decode(latent.to(device, a.dtype))[0].float().cpu()
        except torch.cuda.OutOfMemoryError:
            return None  # naechster Versuch ausserhalb des except-Blocks (Traceback haelt sonst Zwischenwerte)

    torch.cuda.empty_cache()
    pixel = dekodieren(ae_dec)
    if pixel is not None and ae_dec is ae.ae16 and not torch.isfinite(pixel).all():
        # fp16 kann bei einzelnen Bildern ueberlaufen: dann einmal in fp32 (gleiche Rechnung wie Modus "fp32")
        log("VAE fp16: NaN/Inf im Bild - dekodiere in fp32 nach")
        zeiten["vae"] = "fp32 (Rueckfall von fp16)"
        ae_dec = ae.ae32
        pixel = None
        gc.collect()
        torch.cuda.empty_cache()
        pixel = dekodieren(ae_dec)
    if pixel is None:
        # Notfallweg: nicht aktive LoRAs verwerfen und den Text-Encoder (~8 GB, wird hier nicht gebraucht) kurz in den
        # Arbeitsspeicher schieben. Gleiche Rechnung, also pixelgleiches Bild; kostet nur ein paar Sekunden.
        gc.collect()  # Zwischenwerte des gescheiterten Versuchs freigeben
        weg = schalter.cache_leeren()
        te = getattr(kodiere, "text_embedder", None)
        verschoben = te is not None and next(te.parameters()).is_cuda  # evtl. schon ausgelagert (erzeuge_mit_reserve)
        t_te = time.time()
        if verschoben:
            te.to("cpu")
        torch.cuda.empty_cache()
        kacheln = 0
        try:
            pixel = dekodieren(ae_dec)
            if pixel is None:
                # Bild zu gross fuer einen Decode am Stueck (Modus "alt" ab ~1536 px): in ueberlappenden 1024er-
                # Kacheln. Achtung: GroupNorm/Attention sehen dann nur die Kachel -> leicht andere Farben.
                gc.collect()
                torch.cuda.empty_cache()
                pixel, kacheln = vae_kacheln(ae_dec, latent, device)
                zeiten["vae_tiles"] = kacheln
        finally:
            if verschoben:
                te.to(device)
            ergebnis = "ok" if pixel is not None else "gescheitert"
            if kacheln:
                ergebnis = f"in {kacheln} Kacheln dekodiert"
            log(f"Speicher knapp beim Dekodieren - {weg} LoRA(s) aus dem Cache entfernt, Text-Encoder ausgelagert, "
                f"zweiter Versuch {ergebnis} ({time.time() - t_te:.1f} s)")
    if not torch.isfinite(pixel).all():
        raise RuntimeError("Bild enthaelt NaN/Inf (Ueberlauf?)")
    pixel = ((pixel + 1) / 2).clamp(0, 1)
    arr = (pixel.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    bild = Image.fromarray(arr)
    zeiten["decode_s"] = round(time.time() - t0, 2)
    zeiten["total_s"] = round(time.time() - t_start, 2)

    meta = dict(t["meta"])
    meta.update({"duration_s": zeiten["total_s"], "timings": zeiten, "gpu_worker": srv.wid, "precision": praezision,
                 "vae_decode": zeiten["vae"], "model_version": t.get("dit_version"),
                 "flash_kernel": flash_gfx906.AVANTI128
                 + ("+turbo-int8qk" if basis is True or basis == "voll" else "")
                 + ("+w8a8" if basis in ("w8a8", "voll") and praezision == "mixed" else "")
                 + ("+smoothquant" if glatt else "")
                 + (f"+fp16x{fp16_schritte}" if fp16_schritte else "")})
    if t.get("turbo") in STUFEN:
        meta["turbo_stage"] = t["turbo"]
    png = PngImagePlugin.PngInfo()
    text = json.dumps(meta, ensure_ascii=False)
    png.add_text("unsloth", text)
    png.add_text("flux_train", text)
    os.makedirs(os.path.dirname(t["out_path"]), exist_ok=True)
    tmp = t["out_path"] + ".tmp"
    bild.save(tmp, format="PNG", pnginfo=png)
    os.replace(tmp, t["out_path"])
    log(f"Auftrag {tid} fertig: {zeiten}")
    return {"meta": meta}


if __name__ == "__main__":
    main()
