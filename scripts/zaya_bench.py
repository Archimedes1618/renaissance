r"""ZAYA1.5-8B: GSM8K-Vergleich der schnellen Decode-Pfade (zaya_schnell) fp16 gegen int8-Gewichte, 12.12.2026.

Gierig (FT_ZAYA_TEMP > 0: Sampling mit top_p FT_ZAYA_TOPP), ohne Denken (FT_ZAYA_DENKEN=1: mit), max. FT_ZAYA_MAX_NEU (1536) neue Token, GSM8K-Test die ersten N
(output\bench_daten\gsm8k_test_200.json, wie bei FLUNG), Bewertung ueber \boxed{} bzw. letzte Zahl.
Ein Prozess, beide Modi nacheinander (fp16 ist die Referenz; er stimmt im Argmax mit transformers fp16 ueberein).

Start:  scripts\auf_karte.ps1 -Karte 0 -Skript zaya_bench.py [-Teile fp16,int8]
Ergebnis: output\zaya_bench_<modus>.jsonl, Zusammenfassung am Ende.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zaya_probe as zp  # noqa: E402
import zaya_schnell  # noqa: E402
from flung_bench import GSM_ANHANG, zahl  # noqa: E402

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATEN = os.path.join(WURZEL, "output", "bench_daten")
N = int(os.environ.get("FT_BENCH_GSM", "200"))
MAX_NEU = int(os.environ.get("FT_ZAYA_MAX_NEU", "1536"))  # 512 schnitt ~halb der Antworten ab
DENKEN = os.environ.get("FT_ZAYA_DENKEN") == "1"  # Chat-Vorlage mit enable_thinking=True
TEMP = float(os.environ.get("FT_ZAYA_TEMP", "0"))  # 0 = gierig; Zyphra empfiehlt 0,6 mit top_p 0,95
TOP_P = float(os.environ.get("FT_ZAYA_TOPP", "0.95"))
ZUSATZ = ("_denken" if DENKEN else "") + (f"_t{TEMP:g}" if TEMP > 0 else "")
# Nachlauf: nur die Aufgaben einer frueheren Ergebnisdatei, die dort die Grenze erreicht haben, mit neuer Grenze
NACHLAUF = os.environ.get("FT_ZAYA_NACHLAUF", "")
if NACHLAUF:
    _alt = [json.loads(z) for z in open(NACHLAUF, encoding="utf-8")]
    NUR = {z["id"] for z in _alt if z["tokens"] >= max(z2["tokens"] for z2 in _alt)}
    ZUSATZ += f"_lang{MAX_NEU}"
else:
    NUR = None
EOS = {1, 106}


@torch.no_grad()
def lauf(d, tok, modus, gsm):
    ziel = os.path.join(WURZEL, "output", f"zaya_bench_{modus}{ZUSATZ}.jsonl")
    fertig = set()
    if os.path.exists(ziel):
        fertig = {json.loads(z)["id"] for z in open(ziel, encoding="utf-8")}
    t_start, n_tok, t_dec = time.time(), 0, 0.0
    with open(ziel, "a", encoding="utf-8") as f:
        for i, r in enumerate(gsm):
            aid = f"gsm{i}"
            if aid in fertig or (NUR is not None and aid not in NUR):
                continue
            ids = zp.prompt_ids(tok, r["question"] + GSM_ANHANG, DENKEN)[0].tolist()
            d.reset()
            t0 = zp.synchron()
            gen = torch.Generator(device="cuda").manual_seed(1000 + i)  # fester Seed je Aufgabe
            t = int(d.ziehen(d.prefill(ids), TEMP, TOP_P, gen=gen))
            t1 = zp.synchron()
            toks = [t]
            while len(toks) < MAX_NEU and t not in EOS:
                t = int(d.ziehen(d.schritt(t), TEMP, TOP_P, gen=gen))
                toks.append(t)
            t2 = zp.synchron()
            n_tok += len(toks) - 1
            t_dec += t2 - t1
            text = tok.decode(toks, skip_special_tokens=True)
            gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
            pred = zahl(text)
            zeile = {"id": aid, "text": text, "tokens": len(toks), "prefill_s": round(t1 - t0, 3),
                     "decode_s": round(t2 - t1, 3), "gold": gold, "pred": pred,
                     "richtig": pred is not None and abs(pred - gold) < 1e-6}
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0 or NUR is not None:
                zp.log(f"{modus} {aid}: {len(toks)} Tok, richtig {zeile['richtig']}")
    zp.log(f"{modus}{ZUSATZ} fertig in {time.time() - t_start:.0f} s, Decode {n_tok / max(t_dec, 1e-9):.1f} tok/s")


def auswerten(modi):
    erg = {}
    for m in modi:
        p = os.path.join(WURZEL, "output", f"zaya_bench_{m}{ZUSATZ}.jsonl")
        if os.path.exists(p):
            erg[m] = {z["id"]: z for z in map(json.loads, open(p, encoding="utf-8"))}
    for m, e in erg.items():
        n = len(e)
        r = sum(z["richtig"] for z in e.values())
        tok_s = sum(z["tokens"] - 1 for z in e.values()) / max(sum(z["decode_s"] for z in e.values()), 1e-9)
        zp.log(f"{m}: {r}/{n} = {r / max(n, 1) * 100:.1f} %, Decode {tok_s:.1f} tok/s, "
               f"mittlere Laenge {sum(z['tokens'] for z in e.values()) / max(n, 1):.0f} Tok")
    if "fp16" in erg and "int8" in erg:
        gem = set(erg["fp16"]) & set(erg["int8"])
        gleich = sum(erg["fp16"][i]["text"] == erg["int8"][i]["text"] for i in gem)
        ant = sum(erg["fp16"][i]["pred"] == erg["int8"][i]["pred"] for i in gem)
        zp.log(f"int8 gegen fp16: Text identisch {gleich}/{len(gem)}, gleiche Antwort {ant}/{len(gem)}")


def main():
    modi = ",".join(sys.argv[1:]).split(",") if len(sys.argv) > 1 else ["fp16", "int8"]
    if modi == ["auswerten"]:
        auswerten(["fp16", "int8"])
        return
    zp.qknorm_fp32()
    modell, tok = zp.laden()
    gsm = json.load(open(os.path.join(DATEN, "gsm8k_test_200.json"), encoding="utf-8"))[:N]
    for m in modi:
        d = zaya_schnell.ZayaSchnell(modell, max_len=MAX_NEU + 512, int8=(m == "int8"))
        lauf(d, tok, m, gsm)
        del d
        torch.cuda.empty_cache()
    auswerten(["fp16", "int8"])


if __name__ == "__main__":
    main()
