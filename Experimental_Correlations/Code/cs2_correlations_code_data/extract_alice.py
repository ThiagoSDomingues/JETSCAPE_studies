"""Extract ALICE 2506.10394 Fig. 4 (<pT>norm vs <dNch/deta>norm, 9 estimators) from vector PDF.
Error bars in the figure = stat (+) syst combined (caption)."""
import sys, pymupdf, numpy as np, json
pg = pymupdf.open(sys.argv[1])[0]
dr = pg.get_drawings()
# panel -> (page-x range, page-y range, X(py), Y(px))
Xl = lambda py: 1.0 + (423.2 - py) / 66.46 * 0.1
Xr = lambda py: 1.0 + (187.93 - py) / 66.46 * 0.1
Yb = lambda px: 1.0 + (228.44 - px) / 31.68 * 0.005
Yt = lambda px: 1.0 + (95.39 - px) / 31.68 * 0.005
Yet = lambda px: 1.0 + (254.88 - px) / 51.17 * 0.02
panels = {"BL": ((139.74, 272.79), (263.69, 498.97), Xl, Yb),
          "TL": ((6.69, 139.74), (263.69, 498.97), Xl, Yt),
          "TR": ((6.69, 139.74), (28.42, 263.69), Xr, Yt),
          "BR": ((139.74, 272.79), (28.42, 263.69), Xr, Yet)}
est = {  # label: (color, n_items of marker path, panel, published c_s^2 (total unc))
 "I":   ((1.0, 0.0, 0.0), 2,  "BL", (0.1369, 0.0017)),
 "V":   ((0.0, 0.6, 0.0), 10, "BL", (0.1773, 0.0068)),
 "II":  ((1.0, 0.2, 0.0), 12, "TL", (0.1795, 0.0086)),
 "VI":  ((0.8, 0.8, 0.0), 12, "TL", (0.1873, 0.0145)),
 "VII": ((0.0, 0.8, 0.8), 12, "TR", (0.2083, 0.0250)),
 "VIII":((0.8, 0.0, 0.8), 8,  "TR", (0.1473, 0.0122)),
 "IX":  ((0.0, 0.0, 0.0), 12, "TR", (0.1146, 0.0072)),
 "III": ((0.0, 0.0, 1.0), 4,  "BR", (0.4374, 0.0185)),
}
def inside(r, pr):
    (x0, x1), (y0, y1) = pr[0], pr[1]
    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
    return x0 + 1 < cx < x1 - 1 and y0 + 1 < cy < y1 - 1
def close(a, b):
    return a is not None and len(a) == 3 and max(abs(u - v) for u, v in zip(a, b)) < 1e-3
out = {}
for lab, (col, nit, pan, pub) in est.items():
    pr = panels[pan]; X, Y = pr[2], pr[3]
    mk = [d for d in dr if d['type'] == 'f' and close(d.get('fill'), col) and len(d['items']) == nit and inside(d['rect'], pr)]
    strokes = [d for d in dr if d['type'] == 's' and close(d.get('color'), col) and len(d['items']) == 1]
    rows = []
    for d in mk:
        cx, cy = (d['rect'].x0 + d['rect'].x1) / 2, (d['rect'].y0 + d['rect'].y1) / 2
        px = []
        for s in strokes:
            a, b = s['items'][0][1], s['items'][0][2]
            seg_len = ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** .5
            if abs(a.y - cy) < 1.2 and abs(b.y - cy) < 1.2 and min(abs(a.x - cx), abs(b.x - cx)) < 6 \
                    and seg_len < 25 and abs(a.y - b.y) < 0.05 and pr[0][0] + 0.5 < min(a.x, b.x) and max(a.x, b.x) < pr[0][1] - 0.5:
                px += [a.x, b.x]
        if not px:
            px = [cx, cx]
        lo_px, hi_px = min(px), max(px)
        if hi_px - lo_px < 1e-6:
            continue                      # legend marker (no error bar drawn)
        yup, ydn = Y(lo_px), Y(hi_px)
        y = 0.5 * (yup + ydn)             # bar midpoint (marker bbox centre is biased for stars/triangles)
        rows.append((X(cy), y, yup - y, y - ydn, Y(cx)))
    rows = sorted(rows)
    out[lab] = {"panel": pan, "published_cs2": pub, "rows": rows}
    r = np.array(rows)
    print(f"{lab:5s} {pan} n={len(r):2d}  x:[{r[:,0].min():.3f},{r[:,0].max():.3f}]  "
          f"|bbox-mid| max {np.max(abs(r[:,4]-r[:,1])):.5f}  err range [{r[:,2].min():.5f},{r[:,2].max():.5f}]")
json.dump(out, open(sys.argv[2], "w"), indent=1)
