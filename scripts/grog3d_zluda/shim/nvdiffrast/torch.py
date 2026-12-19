"""rasterize/interpolate wie nvdiffrast, fuer orthografische 2D-Dreiecke (w = 1, z = 0), wie Grog3Ds Bake sie nutzt.

rast[..., 0:2] = baryzentrische (u, v) mit Punkt = u*p0 + v*p1 + (1-u-v)*p2, rast[..., 2] = z/w, rast[..., 3] =
Dreiecks-ID + 1 (0 = leer). Pixelmitte (x+0.5, y+0.5); Zeile y waechst mit der Clip-y-Koordinate (Zeile 0 bei y = -1).
Ueberlappungen (nur an Kanten): je Buendel gewinnt das Dreieck mit der hoechsten Nummer (gleiche Eingabe, gleiche
Textur); Tiefentest entfaellt (alle z = 0).
Rasterung je Dreieck ueber seine Bounding Box, nach Boxgroesse gebuendelt."""
import torch

KACHEL = 16_000_000   # Kandidaten-Pixel je Durchgang


class RasterizeCudaContext:
    def __init__(self, *a, **k):
        pass


RasterizeGLContext = RasterizeCudaContext


@torch.no_grad()
def rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True):
    H, W = int(resolution[0]), int(resolution[1])
    dev = pos.device
    p = pos[0]
    xy = p[:, :2] / p[:, 3:4]
    z = p[:, 2] / p[:, 3]
    px = (xy[:, 0] + 1) * 0.5 * W - 0.5     # Pixelkoordinate der Mitte
    py = (xy[:, 1] + 1) * 0.5 * H - 0.5
    t = tri.long()
    x0, x1, x2 = px[t[:, 0]], px[t[:, 1]], px[t[:, 2]]
    y0, y1, y2 = py[t[:, 0]], py[t[:, 1]], py[t[:, 2]]
    xmin = torch.ceil(torch.minimum(torch.minimum(x0, x1), x2)).clamp(0, W - 1).long()
    xmax = torch.floor(torch.maximum(torch.maximum(x0, x1), x2)).clamp(-1, W - 1).long()
    ymin = torch.ceil(torch.minimum(torch.minimum(y0, y1), y2)).clamp(0, H - 1).long()
    ymax = torch.floor(torch.maximum(torch.maximum(y0, y1), y2)).clamp(-1, H - 1).long()
    bw, bh = (xmax - xmin + 1).clamp_min(0), (ymax - ymin + 1).clamp_min(0)
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    rast = torch.zeros(1, H, W, 4, device=dev)
    flat = rast.view(-1, 4)
    seite = torch.maximum(bw, bh)
    # nach Boxgroesse buendeln (naechste Zweierpotenz), damit das Kandidatengitter je Buendel klein bleibt
    stufe = torch.ceil(torch.log2(seite.clamp_min(1).float())).long()
    for st in torch.unique(stufe[(bw > 0) & (bh > 0) & (area != 0)]).tolist():
        n = 1 << st
        ids = torch.nonzero((stufe == st) & (bw > 0) & (bh > 0) & (area != 0)).flatten()
        je = max(1, KACHEL // (n * n))
        off = torch.arange(n, device=dev)
        for s in range(0, ids.numel(), je):
            i = ids[s:s + je]
            gx = xmin[i, None, None] + off[None, None, :]       # [m, 1, n]
            gy = ymin[i, None, None] + off[None, :, None]       # [m, n, 1]
            innen = (gx <= xmax[i, None, None]) & (gy <= ymax[i, None, None])
            fx, fy = gx.float(), gy.float()
            a_ = area[i, None, None]
            w0 = ((x1[i, None, None] - fx) * (y2[i, None, None] - fy) - (x2[i, None, None] - fx) * (y1[i, None, None] - fy)) / a_
            w1 = ((x2[i, None, None] - fx) * (y0[i, None, None] - fy) - (x0[i, None, None] - fx) * (y2[i, None, None] - fy)) / a_
            w2 = 1 - w0 - w1
            ok = innen & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            m, r, c = torch.nonzero(ok, as_tuple=True)
            if m.numel() == 0:
                continue
            tri_i = i[m]
            pix = (gy[m, r, 0] * W + gx[m, 0, c])
            # gemeinsame Kanten: doppelte Pixel vor dem Schreiben aufloesen, sonst gewinnt je Lauf ein anderes Dreieck
            sieger = torch.zeros(H * W, dtype=torch.long, device=dev).scatter_reduce_(0, pix, tri_i + 1, "amax")
            k = torch.nonzero(sieger[pix] == tri_i + 1).flatten()
            m, r, c, tri_i, pix = m[k], r[k], c[k], tri_i[k], pix[k]
            zz = w0[m, r, c] * z[t[tri_i, 0]] + w1[m, r, c] * z[t[tri_i, 1]] + w2[m, r, c] * z[t[tri_i, 2]]
            flat[pix] = torch.stack([w0[m, r, c], w1[m, r, c], zz, (tri_i + 1).float()], -1)
    return rast, None


@torch.no_grad()
def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    a = attr[0] if attr.dim() == 3 else attr
    tid = rast[..., 3].long() - 1
    gueltig = tid >= 0
    t = tri.long()[tid.clamp_min(0)]                        # [1, H, W, 3]
    u, v = rast[..., 0:1], rast[..., 1:2]
    out = u * a[t[..., 0]] + v * a[t[..., 1]] + (1 - u - v) * a[t[..., 2]]
    out = out * gueltig[..., None]
    return out, None
