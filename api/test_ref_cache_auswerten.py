r"""Auswertung Referenz-K/V-Cache (05.12.2026, Plan Ansatz 9): Aktions-Sheets aus test_referenz.py (FT_SAETZE=aktion,
FT_AUS=test_output\ref_cache). Je Motiv, Stufe und Cache-Variante (_rcN = Intervall N, _abS = Cache erst ab Schritt S):
Entrauschzeit und Abstand zu Gold, getrennt nach Figur und Hintergrund. Die Sheets sind zu ~90 % einfarbiger
Magenta-Hintergrund; schon eine kleine Verschiebung seiner Farbe bestimmt den Rauschabstand des ganzen Bildes. Figur =
Pixel, die im Gold-Bild mehr als 60 vom Hintergrund abweichen, um 3 Pixel erweitert. Je Stufe und Variante Median,
dazu Bootstrap-KI der Figuren-Differenz zur selben Stufe ohne Cache.
Aufruf: python test_ref_cache_auswerten.py   Ergebnis: test_output\ref_cache\ergebnis.txt"""
import glob
import json
import os
import re
import statistics

import numpy as np

from test_hook_auswerten import psnr, rgb

AUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output", "ref_cache")
STUFEN = ["hd", "quality", "speed", "superspeed"]
NAME = re.compile(r"^akt_([0-9a-f]{6})((?:_rc\d+)?(?:_ab\d+)?)_([a-z]+)\.png$")


def ki(diff):
    if len(diff) < 2:
        return diff[0], diff[0]
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(np.array(diff), size=(10000, len(diff)), replace=True), axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def figur_maske(g):
    hg = np.median(g[:40, :40].reshape(-1, 3), 0)
    m = np.linalg.norm(g - hg, axis=2) > 60
    o = m.copy()
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            o |= np.roll(np.roll(m, dy, 0), dx, 1)
    return o


def psnr_m(a, b, m):
    mse = float(((a - b)[m] ** 2).mean())
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    zeiten = {}
    p = os.path.join(AUS, "ergebnisse_mixed.jsonl")
    if os.path.exists(p):
        for z in open(p, encoding="utf-8"):
            z = json.loads(z)
            zeiten[(z["name"], z["stufe"])] = z["denoise_s"]
    bilder = {}
    for p in glob.glob(os.path.join(AUS, "aktion", "akt_*.png")):
        m = NAME.match(os.path.basename(p))
        if m:
            bilder[(m.group(1), m.group(2), m.group(3))] = p
    motive = sorted({k[0] for k in bilder})
    varianten = sorted({k[1] for k in bilder}, key=lambda r: (len(r), r))
    zeilen, werte = [], {}
    for mo in motive:
        gold = bilder.get((mo, "", "gold"))
        if not gold:
            continue
        g = rgb(gold)
        fm = figur_maske(g)
        for st in STUFEN:
            ohne = bilder.get((mo, "", st))
            if not ohne:
                continue
            a = rgb(ohne)
            for va in varianten:
                b = bilder.get((mo, va, st))
                if b is None:
                    continue
                n = rgb(b)
                t, t0 = zeiten.get((f"akt_{mo}{va}", st)), zeiten.get((f"akt_{mo}", st))
                w = {"gold": psnr(n, g), "figur": psnr_m(n, g, fm), "hg": psnr_m(n, g, ~fm),
                     "d_figur": psnr_m(n, g, fm) - psnr_m(a, g, fm), "zu_ohne": psnr_m(n, a, fm),
                     "hg_farbe": np.median(n[~fm], 0), "zeit": (t / t0 - 1) if t and t0 else None, "t": t}
                werte.setdefault((st, va), []).append(w)
                zeilen.append(f"{mo} {st:10s} {va or 'ohne':10s}: Figur {w['figur']:5.1f} dB zu Gold (Diff "
                              f"{w['d_figur']:+5.2f}, zu ohne Cache {w['zu_ohne']:5.1f}), Hintergrund {w['hg']:5.1f} dB "
                              f"(Farbe {w['hg_farbe'].astype(int).tolist()}), ganzes Bild {w['gold']:5.1f} dB, Entrauschen "
                              f"{t if t is not None else '-'} s")
    zeilen.append("\nMedian je Stufe und Variante (Figur / Hintergrund zu Gold, Figuren-Diff zur Stufe ohne Cache [KI]):")
    for st in STUFEN:
        for va in varianten:
            liste = werte.get((st, va))
            if not liste:
                continue
            d = [w["d_figur"] for w in liste]
            k = ki(d)
            tz = [w["zeit"] for w in liste if w["zeit"] is not None]
            zeilen.append(f"  {st:10s} {va or 'ohne':10s} ({len(liste)}): Figur {statistics.median(w['figur'] for w in liste):5.1f} "
                          f"dB (Diff {statistics.median(d):+5.2f} [{k[0]:+.2f}; {k[1]:+.2f}]), Hintergrund "
                          f"{statistics.median(w['hg'] for w in liste):5.1f} dB, ganzes Bild "
                          f"{statistics.median(w['gold'] for w in liste):5.1f} dB, Zeit "
                          + (f"{statistics.median(tz):+5.1%}" if tz else "-"))
    text = "\n".join(zeilen)
    print(text)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
