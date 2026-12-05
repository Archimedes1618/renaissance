r"""Auswertung Plan Ansatz 11 im Bild (05.12.2026): Bilder der 30-Schritte-LoRAs (test_referenz.py, FT_SAETZE=lora11,
FT_AUS=test_output\training_11\bilder). Je Prompt Rauschabstand jeder Variante zum Bild mit der LoRA ohne int8 (voll
und grob 64x64); "ohne" = ohne LoRA zeigt, wie stark die LoRA das Bild ueberhaupt aendert. Dazu je Prompt ein Raster.
Einordnung: noflash = harmlose Rechenabweichung im Training, seed43 = anderes Training gleicher Art.
Aufruf: python test_lora11_auswerten.py   Ergebnis: test_output\training_11\bilder\ergebnis.txt, raster_*.png"""
import os
import statistics

from PIL import Image, ImageDraw

from test_hook_auswerten import grob, psnr, rgb
L11_MOTIVE = ["objektiv", "kamera", "teekanne", "huette"]  # wie test_referenz.L11_PROMPTS (ohne torch-Import)

AUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output",
                   os.environ.get("FT_ORDNER", "training_11"), "bilder")  # 300 Schritte: training_11_300
VARIANTEN = ["ohne", "aus", "noflash", "fp32", "vor", "voll", "seed43"]
STUFE = os.environ.get("FT_L11_STUFE", "hd")


def main():
    zeilen, werte = [], {}
    for motiv in L11_MOTIVE:
        pfade = {v: os.path.join(AUS, "lora11", f"l11_{motiv}_{v}_{STUFE}.png") for v in VARIANTEN}
        da = [v for v in VARIANTEN if os.path.exists(pfade[v])]
        if "aus" not in da:
            continue
        ref = rgb(pfade["aus"])
        teile = []
        for v in da:
            b = rgb(pfade[v])
            if v != "aus":
                w = (psnr(b, ref), psnr(grob(b), grob(ref)))
                werte.setdefault(v, []).append(w)
                teile.append(f"{v} {w[0]:5.1f} ({w[1]:5.1f})")
        zeilen.append(f"{motiv:9s} zu LoRA ohne int8: " + ", ".join(teile))
        bilder = []
        for v in da:
            k = Image.open(pfade[v]).convert("RGB").resize((384, 384))
            d = ImageDraw.Draw(k)
            d.rectangle((0, 0, 90, 18), fill=(0, 0, 0))
            d.text((4, 4), v, fill=(255, 255, 255))
            bilder.append(k)
        raster = Image.new("RGB", (384 * len(bilder), 384))
        for i, k in enumerate(bilder):
            raster.paste(k, (384 * i, 0))
        raster.save(os.path.join(AUS, f"raster_{motiv}.png"))
    zeilen.append("\nMedian ueber die Prompts (dB zu LoRA ohne int8, voll / grob):")
    for v in VARIANTEN:
        if v in werte:
            zeilen.append(f"  {v:8s} {statistics.median(w[0] for w in werte[v]):5.1f} / "
                          f"{statistics.median(w[1] for w in werte[v]):5.1f}  ({len(werte[v])} Prompts)")
    text = "\n".join(zeilen)
    print(text)
    with open(os.path.join(AUS, "ergebnis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
