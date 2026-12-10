import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc
import pymupdf, sys
d = np.loadtxt("cms_fig3.txt")
x, y, su, sd, st = d.T
pg = pymupdf.open(sys.argv[1])[0]
band=[q for q in pg.get_drawings() if q['type']=='f' and q.get('fill')==(1.0,0.0,0.0) and len(q['items'])==87][0]
X = lambda py: 0.8 + (472.1 - py) / 53.0 * 0.05
P = np.array([[it[1].x, it[1].y] for it in band['items']])
print("band Nch range", X(P[:,1]).min().round(4), X(P[:,1]).max().round(4))
def f(n, nk=1.11, s=0.0272):
    z = (n - nk) / s
    return n - s*np.sqrt(2/np.pi)*np.exp(-z**2/2)/erfc(z/np.sqrt(2))
def model(c, n): return (n / f(n))**c
m = x > 1.14
for lab, w in [("unweighted", np.ones(m.sum())), ("1/sys^2", 1/su[m]**2)]:
    r = least_squares(lambda c: (model(c[0], x[m]) - y[m])*np.sqrt(w), [0.24])
    print(lab, "c_s^2 =", round(r.x[0], 4), " npts", m.sum())
