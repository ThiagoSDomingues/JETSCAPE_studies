import numpy as np, pymupdf, sys
from scipy.special import erfc
from scipy.optimize import least_squares
pg = pymupdf.open(sys.argv[1])[0]
X = lambda py: 0.8 + (472.1 - py) / 53.0 * 0.05
Y = lambda px: 1.0 + (276.58 - px) / 42.33 * 0.005
pts=[]
for q in pg.get_drawings():
    if q['type']=='s' and q.get('color')==(0.0,0.0,0.0) and len(q['items'])==49:
        for it in q['items']: pts.append((X(it[1].y), Y(it[1].x)))
pts=np.array(sorted(pts)); xc, yc = pts.T
print("fit-curve range", xc.min().round(4), xc.max().round(4))
def f(n, nk, s):
    z=(n-nk)/s; return n - s*np.sqrt(2/np.pi)*np.exp(-z**2/2)/erfc(z/np.sqrt(2))
for nk, s in [(1.11,0.0272)]:
    r=least_squares(lambda c: (n_:=(xc/f(xc,nk,s))**c[0]) - yc, [0.24]); print("fixed knee", nk, s, "c=",r.x.round(4), "rms", np.std(r.fun).round(6))
r=least_squares(lambda p: (xc/f(xc,p[1],p[2]))**p[0] - yc, [0.24,1.11,0.0272]); print("free:", r.x.round(4), "rms", np.std(r.fun).round(6))
# also simple power with free normalisation: y = A x^c
r=least_squares(lambda p: p[0]*xc**p[1]-yc,[0.97,0.2]); print("A x^c:", r.x.round(4))
np.savetxt("cms_fitcurve.txt", pts, fmt="%.6f")
