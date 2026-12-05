r"""Auswertung Plan Ansatz 8b (05.12.2026): Training 512 px mixed, 30 Schritte, mit / ohne Gradient Checkpointing.
Liest die Logs von api\test_output\training_8b\lauf.ps1 (UTF-16 von Tee-Object), die VRAM-Mitschnitte
(scripts\vram_mitschnitt.ps1) und vergleicht die gelernten LoRAs.
Zeit je Schritt: Zeitstempel von Schritt 5 bis 30 (ohne Anlauf), dazu musubis Mittel ueber alle 30.
Aufruf: python test_training_8b_auswerten.py   Ergebnis: test_output\training_8b\ergebnis.txt"""
import glob
import os
import re
from datetime import datetime

AUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output",
                   os.environ.get("FT_ORDNER", "training_8b"))  # auch training_11 (Plan Ansatz 11)
SCHRITT = re.compile(r"^(\d\d:\d\d:\d\d) steps:.*?\| *(\d+)/(\d+) \[[^,]*, *([\d.]+)s/it, avr_loss=([\d.]+)")


def lesen(p):
    roh = open(p, "rb").read()
    return roh.decode("utf-16" if roh[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")


def auswerten(fall):
    erst, loss, sit = {}, {}, None
    for z in lesen(os.path.join(AUS, f"log_{fall}.txt")).splitlines():
        m = SCHRITT.match(z)
        if m:
            n = int(m.group(2))
            erst.setdefault(n, datetime.strptime(m.group(1), "%H:%M:%S"))
            loss[n] = float(m.group(5))
            sit = float(m.group(4))
            gesamt = int(m.group(3))
    je = (erst[gesamt] - erst[5]).total_seconds() / (gesamt - 5)
    pv = os.path.join(AUS, f"vram_{fall}.txt")  # optional (bei parallelen Laeufen ohne Mitschnitt)
    vram = ([float(z.split()[1].replace(",", ".")) for z in lesen(pv).splitlines() if len(z.split()) == 2]
            if os.path.exists(pv) else [])
    return {"je": je, "sit": sit, "loss": [loss.get(n) for n in range(1, gesamt + 1)], "vram": max(vram) if vram else None}


def lora_vergleich(a, b):
    """Abstand der gelernten Aenderung dW = up @ down (ohne alpha/rank, bei gleicher Konfiguration gleich) ueber alle
    Module: ||dW_a - dW_b|| / ||dW_b||, dazu ||dW_a||, ||dW_b||. (Die Gewichte selbst taugen nicht: lora_down ist
    zufaellig initialisiert und aendert sich in 30 Schritten kaum, lora_up startet bei 0.)"""
    import torch
    from safetensors.torch import load_file
    x, y = load_file(a), load_file(b)
    num = na = nb = 0.0
    for k in x:
        if not k.endswith("lora_up.weight"):
            continue
        d = k.replace("lora_up", "lora_down")
        with torch.no_grad():
            wa = x[k].float() @ x[d].float()
            wb = y[k].float() @ y[d].float()
        num += ((wa - wb) ** 2).sum().item()
        na += (wa ** 2).sum().item()
        nb += (wb ** 2).sum().item()
    return (num / nb) ** 0.5, na ** 0.5, nb ** 0.5


def main():
    faelle = sorted(os.path.basename(p)[4:-4] for p in glob.glob(os.path.join(AUS, "log_*.txt")))
    zeilen, r = [], {}
    for f in faelle:
        try:
            r[f] = auswerten(f)
        except Exception as e:  # noqa: BLE001
            zeilen.append(f"{f}: nicht auswertbar ({e})")
            continue
        w = r[f]
        vr = f"{w['vram']:5.2f} GB" if w["vram"] is not None else "-"
        zeilen.append(f"{f:12s} {w['je']:5.2f} s/Schritt (ab Schritt 5), musubi {w['sit']:.2f} s/it, VRAM-Spitze {vr}, "
                      f"Loss Ende {w['loss'][-1]}")
    for f in r:
        ls = r[f]["loss"]
        ls = ls if len(ls) <= 30 else ls[9::10]  # lange Laeufe: jeden 10. Schritt
        zeilen.append(f"  Loss {f:12s} " + " ".join(f"{v:.3f}" if v is not None else "-" for v in ls))
    mit = [r[f]["je"] for f in r if f.startswith("mit_gc")]
    ohne = [r[f]["je"] for f in r if f.startswith("ohne_gc")]
    if mit and ohne:
        a, b = sum(mit) / len(mit), sum(ohne) / len(ohne)
        zeilen.append(f"\nMittel: mit Checkpointing {a:.2f} s, ohne {b:.2f} s je Schritt ({(b - a) / a:+.1%})")
    loras = {os.path.basename(p)[:-12].split("_", 1)[1]: p for p in glob.glob(os.path.join(AUS, "lora", "*.safetensors"))
             if "-step" not in p}
    namen = sorted(loras)
    for i, a in enumerate(namen):
        for b in namen[i + 1:]:
            rel, na, nb = lora_vergleich(loras[a], loras[b])
            zeilen.append(f"LoRA-Aenderung {a} <-> {b}: rel. Abstand {rel:.2e} (Norm dW {na:.4f} / {nb:.4f})")
    text = "\n".join(zeilen)
    print(text)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
