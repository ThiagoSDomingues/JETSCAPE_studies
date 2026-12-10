"""Load CMS HEPData Figure 3 (ins2747107 v1), keeping track of the number of
decimals of each central value (rounding noise)."""
import csv, numpy as np
def load_cms_hep(path="hep/Figure3.csv"):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("$") or not line.strip():
                continue
            c = next(csv.reader([line]))
            ystr = c[3]
            dec = len(ystr.split(".")[1]) if "." in ystr else 0
            rows.append([float(c[0]), float(ystr), float(c[4]), float(c[6]), 10.0 ** (-dec)])
    a = np.array(rows)
    return dict(x=a[:, 0], y=a[:, 1], stat=a[:, 2], sys=a[:, 3], quantum=a[:, 4],
                rnd=a[:, 4] / np.sqrt(12))     # rms of uniform rounding error
