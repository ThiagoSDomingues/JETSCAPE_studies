"""Extract CMS HIN-23-003 Fig. 3 (<pT>/<pT>^0 vs Nch/Nch^0) from the vector PDF.
Page is rotated: page-y <-> Nch axis, page-x <-> <pT> ratio axis."""
import sys, pymupdf, numpy as np
pg = pymupdf.open(sys.argv[1])[0]
dr = pg.get_drawings()
X = lambda py: 0.8 + (472.1 - py) / 53.0 * 0.05          # Nch/Nch0
Y = lambda px: 1.0 + (276.58 - px) / 42.33 * 0.005       # <pT>/<pT>0
mk = [d for d in dr if d['type']=='f' and d.get('fill')==(1.0,0.0,0.0) and len(d['items'])==2]
cx = np.array([(d['rect'].y0+d['rect'].y1)/2 for d in mk])
cy = np.array([(d['rect'].x0+d['rect'].x1)/2 for d in mk])
o = np.argsort(-cx); cx, cy = cx[o], cy[o]
# drop legend marker (outside plot region: legend at page-x ~80, Nch-y ~400)
keep = ~((cy < 100) & (cx > 380))
cx, cy = cx[keep], cy[keep]
x, y = X(cx), Y(cy)
band = [d for d in dr if d['type']=='f' and d.get('fill')==(1.0,0.0,0.0) and len(d['items'])==87][0]
P = np.array([[it[1].x, it[1].y] for it in band['items'] if it[0]=='l'] +
             [[band['items'][-1][2].x, band['items'][-1][2].y]])
bx, by = X(P[:,1]), Y(P[:,0])
# polygon = upper edge one way, lower edge back; split at turning point in x
i_turn = np.argmax(bx) if bx[0] < bx[len(bx)//2] else np.argmin(bx)
e1x, e1y = bx[:i_turn+1], by[:i_turn+1]
e2x, e2y = bx[i_turn:], by[i_turn:]
def interp(ex, ey, xq):
    o = np.argsort(ex); return np.interp(xq, ex[o], ey[o])
u1, u2 = interp(e1x, e1y, x), interp(e2x, e2y, x)
hi, lo = np.maximum(u1, u2), np.minimum(u1, u2)
sys_up, sys_dn = hi - y, y - lo
# stat bars visible for last two points
stat = np.full(len(x), np.nan)
for (a, b, py) in [(103.21, 117.11, 25.85), (114.52, 123.33, 41.34)]:
    i = np.argmin(abs(cx - py)); stat[i] = (Y(a) - Y(b)) / 2
np.savetxt(sys.argv[2], np.c_[x, y, sys_up, sys_dn, stat],
           header="Nch/Nch0  pT/pT0  sys_up  sys_dn  stat(nan=hidden by marker)", fmt="%.6f")
print(len(x), "points; band polygon pts", len(P), "turn idx", i_turn)
for r in np.c_[x, y, sys_up, sys_dn, stat]: print(" ".join(f"{v:9.5f}" for v in r))
