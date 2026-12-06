r"""Uebersicht Gesamtgewinn (06.12.2026): Branch "performance" gegen den Ausgangsstand 24.11.2026 ("alt": Flash alt,
mixed, VAE alt, LoRA-Hook alt, ohne Turbo/Kernel), Entrauschen und aequivalente TFLOPS bei 1024 / 1536 / 2048 px.
Gleiche Eingaben: Zauberer-Lauf-Sheet, v4ext2-Endstand (Rank 128), Seed 11, 20 Schritte, Guidance 5, eine Karte.
Daten: test_output\gesamt\ergebnisse_mixed.jsonl (Satz "gesamt" aus test_referenz.py, performance-Stufen) und die
Stufe "alt" der Referenzreihe (C:\flux-train\api\test_output\referenz\ergebnisse_mixed.jsonl, nur gelesen).
TFLOPS = FLOPs der vollen Rechnung (test_referenz.py flops_je_durchlauf) / Entrauschzeit.
Aufruf: python uebersicht_gesamt.py   Ergebnis: docs\results\uebersicht_gesamt.png"""
import json
import os

from PIL import Image, ImageDraw

from uebersicht_performance import F, F_GROSS, F_KLEIN, F_TITEL, FLAECHE, GITTER, TINTE, TINTE2, strich_linie, zahl

API = os.path.dirname(os.path.abspath(__file__))
# FT_DISTILLED=1: distilled-DiT (klein-4b, 8 Schritte), Ausgangsstand aus derselben Messreihe (test_output\gesamt_distilled)
DISTILLED = os.environ.get("FT_DISTILLED") == "1"
ZIEL = os.path.join(os.path.dirname(API), "docs", "results",
                    "uebersicht_gesamt_distilled.png" if DISTILLED else "uebersicht_gesamt.png")
GES = os.path.join(API, "test_output", "gesamt_distilled" if DISTILLED else "gesamt", "ergebnisse_mixed.jsonl")
REF = r"C:\flux-train\api\test_output\referenz\ergebnisse_mixed.jsonl"
GROESSEN = [1024, 1536, 2048]
# Reihenfolge = Legende; Farben der dataviz-Referenzpalette in fester Folge (validate_palette.js: alles PASS,
# Kontrast-WARN fuer Orange/Aqua/Gelb -> direkte Beschriftung am Linienende). Ausgangsstand neutral, gestrichelt.
SERIEN = [("alt", "Stand 24.11. (Ausgangsstand)", TINTE2), ("hd", "hd", "#257de0"), ("hdfast", "hdfast", "#f47230"),
          ("quality", "quality", "#00b894"), ("speed", "speed", "#f2a600"), ("superspeed", "superspeed", "#6a4ce2")]


def laden():
    werte = {}
    with open(GES, encoding="utf-8") as f:
        for z in f:
            z = json.loads(z)
            if z["satz"] == "gesamt" and (DISTILLED or z["stufe"] != "alt") and z["groesse"] in GROESSEN:
                werte[(z["stufe"], z["groesse"])] = (z["denoise_s"], z["flops"])
    if DISTILLED:
        return werte
    with open(REF, encoding="utf-8") as f:
        for z in f:
            z = json.loads(z)
            if z["satz"] == "reihe" and z["stufe"] == "alt" and z["name"] == f"v4ext2_zauberer_{z['groesse']}" \
                    and z["groesse"] in GROESSEN:
                werte[("alt", z["groesse"])] = (z["denoise_s"], z["flops"])
    return werte


def linien(z, box, titel, unter, daten, fmt, faktor=None):
    """daten {stufe: {groesse: wert}}; Linien mit Punkten, Beschriftung am rechten Ende (Abstand mind. 17 px)."""
    x0, y0, x1, y1 = box
    z.text((x0, y0), titel, font=F_TITEL, fill=TINTE)
    z.text((x0, y0 + 22), unter, font=F_KLEIN, fill=TINTE2)
    L, R, O, U = x0 + 52, x1 - 250, y0 + 60, y1 - 34
    alle = [w for d in daten.values() for w in d.values()]
    hi = max(alle)
    schritt = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500) if hi / s <= 6)
    hi = -(-hi * 1.05 // schritt) * schritt
    yv = lambda w: U - w / hi * (U - O)  # noqa: E731
    xv = lambda g: L + GROESSEN.index(g) / (len(GROESSEN) - 1) * (R - L)  # noqa: E731
    w = 0
    while w <= hi + 1e-9:
        z.line([(L, yv(w)), (R, yv(w))], fill=GITTER, width=1)
        z.text((L - 8, yv(w)), zahl(w, "{:g}"), font=F_KLEIN, fill=TINTE2, anchor="rm")
        w += schritt
    for g in GROESSEN:
        z.text((xv(g), U + 8), f"{g} px", font=F_KLEIN, fill=TINTE2, anchor="mt")
    z.line([(L, U), (R, U)], fill=TINTE2, width=1)
    enden = []
    for stufe, name, farbe in SERIEN:
        d = daten.get(stufe, {})
        pkt = [(xv(g), yv(d[g])) for g in GROESSEN if g in d]
        if len(pkt) > 1:
            if stufe == "alt":
                for a, b in zip(pkt, pkt[1:]):
                    strich_linie(z, a, b, farbe)
            else:
                z.line(pkt, fill=farbe, width=2, joint="curve")
        for x, y in pkt:
            z.ellipse([x - 6, y - 6, x + 6, y + 6], fill=FLAECHE)
            if stufe == "alt":
                z.ellipse([x - 4.5, y - 4.5, x + 4.5, y + 4.5], fill=FLAECHE, outline=farbe, width=2)
            else:
                z.ellipse([x - 4.5, y - 4.5, x + 4.5, y + 4.5], fill=farbe)
        if GROESSEN[-1] in d:
            text = f"{name}  {zahl(d[GROESSEN[-1]], fmt)}"
            if faktor and stufe != "alt" and GROESSEN[-1] in daten.get("alt", {}):
                text += f"  ({zahl(faktor(daten['alt'][GROESSEN[-1]], d[GROESSEN[-1]]), '{:.1f}')}×)"
            enden.append([yv(d[GROESSEN[-1]]), text, farbe, stufe])
    enden.sort(key=lambda e: e[0])
    for i in range(1, len(enden)):  # Beschriftungen auseinanderschieben
        enden[i][0] = max(enden[i][0], enden[i - 1][0] + 17)
    for y, text, farbe, stufe in enden:
        z.line([(R + 6, y), (R + 18, y)], fill=farbe, width=2)
        z.text((R + 24, y), text, font=F_KLEIN, fill=TINTE, anchor="lm")


def main():
    werte = laden()
    zeit = {s: {g: werte[(s, g)][0] for g in GROESSEN if (s, g) in werte} for s, _, _ in SERIEN}
    tf = {s: {g: werte[(s, g)][1] / werte[(s, g)][0] / 1e12 for g in GROESSEN if (s, g) in werte} for s, _, _ in SERIEN}
    B, H = 1680, 640
    img = Image.new("RGB", (B, H), FLAECHE)
    z = ImageDraw.Draw(img)
    modell = "FLUX.2-klein-4B (distilled)" if DISTILLED else "FLUX.2-klein-base-4B"
    z.text((24, 16), f"{modell} auf MI50/MI60 (gfx906): Gesamtgewinn Branch „performance“ gegenüber dem "
                     "Ausgangsstand 24.11.2026", font=F_GROSS, fill=TINTE)
    lauf = ("8 Schritte, ohne CFG (ein Durchlauf je Schritt)" if DISTILLED else "20 Schritte, Guidance 5")
    z.text((24, 48), f"Zauberer-Lauf-Sheet mit LoRA (v4ext2, Rank 128), Seed 11, {lauf}, eine Karte. "
                     "Ausgangsstand: Flash „alt“, mixed, VAE alt, LoRA-Hook, ohne Turbo und Fusionskernel.",
           font=F, fill=TINTE2)
    z.text((24, 70), "Legende rechts am Linienende; gestrichelt/hohl = Ausgangsstand. Rauschabstand je Stufe: "
                     "docs/zusammenfassung_presets.md.", font=F, fill=TINTE2)
    w = (B - 48) // 2
    linien(z, (24, 104, 24 + w - 24, H - 16), "Entrauschen je Bild [s]",
           "Beschriftung bei 2048 px: Zeit und Beschleunigung gegenüber dem Ausgangsstand", zeit, "{:.0f}",
           faktor=lambda alt, neu: alt / neu)
    linien(z, (24 + w, 104, B - 24, H - 16), "Äquivalente Rechenleistung (DiT) [TFLOPS]",
           "FLOPs der vollen Rechnung / Zeit; Spitze fp16 21,8 TF, int8 43,5 TOPS", tf, "{:.1f}")
    img.save(ZIEL)
    print(ZIEL)
    for s, name, _ in SERIEN:
        print(f"{name:30s}" + "".join(f"{g}: {zeit[s].get(g, float('nan')):7.1f} s {tf[s].get(g, float('nan')):5.1f} TF   "
                                      for g in GROESSEN))


if __name__ == "__main__":
    main()
