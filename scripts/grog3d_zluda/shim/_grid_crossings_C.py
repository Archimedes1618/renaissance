"""LICENSE: derivative work of csrc/grid_crossings.cu of Meta Grog3D (Copyright (c) Meta Platforms, Inc. and
affiliates; portions adapted there from TRELLIS.2, Copyright (c) Microsoft Corporation, MIT). This file is NOT
under the Apache-2.0 license of this repository but under the FAIR Noncommercial Research License
(scripts/grog3d_zluda/LICENSE-FAIR-Grog3D.txt): non-commercial research use only.

Ersatz fuer grog3d.utils._grid_crossings_C (csrc/grid_crossings.cu): Kreuzungen der Gitterkanten mit einem
Dreiecksnetz, in PyTorch vektorisiert. Gleiche Regeln wie der CUDA-Kernel:

- je Dreieck und Kantenrichtung a (b = a+1, c = a+2 mod 3): Gitterlinien (I_b, I_c) im Bereich
  ceil(min/vs) .. floor(max/vs), begrenzt auf [lo+1, hi] und auf hoechstens 5 Linien je Achse (sonst "Ueberlauf");
- Punkt-im-Dreieck in der (b, c)-Ebene ueber baryzentrische Gewichte (orientierungsunabhaengig), p[a] interpoliert;
- ia = floor(p[a]/vs_a) muss in [lo, hi) liegen;
- je Kreuzung vier Datensaetze (db, dc in {0,1}): Zelle mit coord[a] = ia, coord[b] = I_b-1+db, coord[c] = I_c-1+dc,
  flag_axis = a nur fuer (0,0), sonst -1, Punkt (p[a], I_b*vs_b, I_c*vs_c).
Reihenfolge der Datensaetze: Dreieck, dann a, I_b, I_c wie im Kernel (dort ueber Zaehlen + Praefixsumme).
"""
import torch

MAX_SPAN = 5
STUECK = 200_000  # Dreiecke je Durchgang (Speicher)


def _bereich(lo_v, hi_v, vs, g_lo, g_hi):
    a = torch.ceil(lo_v / vs).int().clamp_min(g_lo + 1)
    b = torch.floor(hi_v / vs).int().clamp_max(g_hi)
    trunc = (b - a + 1) > MAX_SPAN
    b = torch.where(trunc, a + MAX_SPAN - 1, b)
    return a, b + 1, trunc


@torch.no_grad()
def mesh_to_grid_crossings_cuda(vertices, faces, face_batch, transform, voxel_size, grid_range):
    dev = vertices.device
    F = faces.shape[0]
    vs = voxel_size.float().tolist()
    glo = grid_range[0].tolist()
    ghi = grid_range[1].tolist()
    batched = face_batch.numel() > 0
    ueberlauf = 0
    teile_cells, teile_flag, teile_pts, teile_ord = [], [], [], []
    for s in range(0, F, STUECK):
        e = min(F, s + STUECK)
        fi = faces[s:e]
        bi = face_batch[s:e].long() if batched else torch.zeros(e - s, dtype=torch.long, device=dev)
        xf = transform[bi]                                            # [T, 3, 4]
        v = vertices[fi]                                              # [T, 3, 3]  (Ecke, xyz)
        t = torch.einsum("tij,tkj->tki", xf[:, :, :3], v) + xf[:, None, :, 3]   # p' = R p + t
        T = t.shape[0]
        mn, mx = t.min(1).values, t.max(1).values                     # [T, 3]
        ar = torch.arange(MAX_SPAN, device=dev)
        trunc_any = torch.zeros(T, dtype=torch.bool, device=dev)
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            b_lo, b_hi, tb = _bereich(mn[:, b], mx[:, b], vs[b], glo[b], ghi[b])
            c_lo, c_hi, tc = _bereich(mn[:, c], mx[:, c], vs[c], glo[c], ghi[c])
            if a == 0:
                trunc_any = tb | tc
            ib = b_lo[:, None, None] + ar[None, :, None]              # [T, 5, 1]
            ic = c_lo[:, None, None] + ar[None, None, :]              # [T, 1, 5]
            gueltig = (ib < b_hi[:, None, None]) & (ic < c_hi[:, None, None])   # [T, 5, 5]
            pb, pc = ib.float() * vs[b], ic.float() * vs[c]
            b0, c0 = t[:, 0, b, None, None], t[:, 0, c, None, None]
            b1, c1 = t[:, 1, b, None, None], t[:, 1, c, None, None]
            b2, c2 = t[:, 2, b, None, None], t[:, 2, c, None, None]
            area = (b1 - b0) * (c2 - c0) - (b2 - b0) * (c1 - c0)
            inv = 1.0 / torch.where(area == 0, torch.ones_like(area), area)
            w0 = ((b1 - pb) * (c2 - pc) - (b2 - pb) * (c1 - pc)) * inv
            w1 = ((b2 - pb) * (c0 - pc) - (b0 - pb) * (c2 - pc)) * inv
            w2 = 1.0 - w0 - w1
            pa = w0 * t[:, 0, a, None, None] + w1 * t[:, 1, a, None, None] + w2 * t[:, 2, a, None, None]
            ia = torch.floor(pa / vs[a]).int()
            ok = gueltig & (area != 0) & (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (ia >= glo[a]) & (ia < ghi[a])
            tt, jb, jc = torch.nonzero(ok, as_tuple=True)
            if tt.numel() == 0:
                continue
            IB, IC, IA = ib[tt, jb, 0], ic[tt, 0, jc], ia[tt, jb, jc]
            PA = pa[tt, jb, jc]
            for db in range(2):
                for dc in range(2):
                    coord = torch.empty(tt.numel(), 3, dtype=torch.int32, device=dev)
                    coord[:, a] = IA
                    coord[:, b] = IB - 1 + db
                    coord[:, c] = IC - 1 + dc
                    cells = torch.cat([bi[tt, None].int(), coord], 1)
                    flag = torch.full((tt.numel(),), a if (db == 0 and dc == 0) else -1, dtype=torch.int8, device=dev)
                    p = torch.empty(tt.numel(), 3, dtype=torch.float32, device=dev)
                    p[:, a] = PA
                    p[:, b] = IB.float() * vs[b]
                    p[:, c] = IC.float() * vs[c]
                    # Sortierschluessel: Dreieck, a, I_b, I_c, (db, dc) wie die Schleifen des Kernels
                    ordn = ((((s + tt) * 3 + a) * MAX_SPAN + jb) * MAX_SPAN + jc) * 4 + db * 2 + dc
                    teile_cells.append(cells)
                    teile_flag.append(flag)
                    teile_pts.append(p)
                    teile_ord.append(ordn)
        ueberlauf += int(trunc_any.sum())
    if not teile_cells:
        return (torch.empty(0, 4, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.int8, device=dev),
                torch.empty(0, 3, dtype=torch.float32, device=dev), ueberlauf)
    ordn = torch.cat(teile_ord)
    o = torch.argsort(ordn)
    return torch.cat(teile_cells)[o], torch.cat(teile_flag)[o], torch.cat(teile_pts)[o], ueberlauf
