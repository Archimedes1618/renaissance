"""Cuts an object out of a plain background without a neural network (cv2 only): used by FLiTo (scripts\\flito.py) and
TRELLIS.2 (scripts\\trellis2_zluda.py). No neural background removal: BRIA RMBG is non-commercial."""


def freistellen(bild, schwelle=24, schatten=False):
    """RGBA from an image: its own alpha if it has some; else the background is the colour of the image border,
    flood-filled from the edges. On a coloured (chroma-key) background, e.g. plain green, every border-connected pixel
    of that hue counts as background, and the colour spill on the edges is removed. On white or grey only
    near-background pixels are removed (soft shadows stay).
    schatten=True (TRELLIS.2) also removes the dark core of a shadow on a coloured background: it has the hue and the
    full saturation of the background at any brightness, while reflections on the object are less saturated. A rest of
    shadow under the object made TRELLIS.2 build a floor plate (19.12.2026)."""
    import cv2
    import numpy as np
    from PIL import Image
    if bild.mode == "RGBA" and np.asarray(bild)[..., 3].min() < 255:
        return bild
    rgb = np.asarray(bild.convert("RGB")).astype(np.float32)
    rand = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    hg = np.median(rand, axis=0)
    grau = rgb.mean(-1, keepdims=True)
    chroma = rgb - grau
    hg_chroma = hg - hg.mean()
    staerke = float(np.linalg.norm(hg_chroma))
    if staerke > 40:  # coloured background: by hue (shadows keep it), not by brightness
        richtung = hg_chroma / staerke
        anteil = (chroma @ richtung) / staerke  # 1: as coloured as the background, 0: neutral
        quer = np.linalg.norm(chroma - (chroma @ richtung)[..., None] * richtung, axis=-1)
        nah = (anteil > 0.6) & (quer < 0.35 * staerke)
        innen = (anteil > 0.85) & (quer < 0.25 * staerke)  # enclosed background (helmet visor): nearly pure key colour
    else:
        innen = None
        nah = np.abs(rgb - hg).max(-1) <= schwelle

    def vom_rand(maske):
        _, lab = cv2.connectedComponents(maske.astype(np.uint8), connectivity=4)
        randlab = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        return np.isin(lab, randlab[randlab > 0])

    kreuz = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    hintergrund = cv2.morphologyEx(vom_rand(nah).astype(np.uint8), cv2.MORPH_OPEN, kreuz).astype(bool)
    if innen is not None:
        hintergrund |= cv2.morphologyEx(innen.astype(np.uint8), cv2.MORPH_OPEN, kreuz).astype(bool)
    if schatten and staerke > 40:
        menge = np.linalg.norm(chroma, axis=-1)
        gleich = (chroma @ richtung) / (menge + 1e-6)               # same hue
        satt = menge / (grau[..., 0] + 4) / (staerke / (hg.mean() + 4))   # saturation relative to the background
        ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))    # no leaking along thin dark lines
        dunkel = cv2.morphologyEx((hintergrund | ((gleich > 0.97) & (satt > 0.8))).astype(np.uint8), cv2.MORPH_OPEN,
                                  ellipse).astype(bool)
        hintergrund |= vom_rand(hintergrund | dunkel)
    alpha = cv2.GaussianBlur((~hintergrund).astype(np.float32), (0, 0), 0.7)
    if staerke > 40:  # spill: pull the key hue out of the object (reflections on shiny or white surfaces, edges)
        richtung = hg_chroma / staerke
        an = np.clip(chroma @ richtung, 0, None)[..., None]
        rgb = rgb - an * richtung
    rgb = np.clip(rgb, 0, 255)
    return Image.fromarray(np.concatenate([rgb.round().astype(np.uint8),
                                           (alpha[..., None] * 255).round().astype(np.uint8)], -1), "RGBA")
