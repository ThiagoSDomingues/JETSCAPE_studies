import json, numpy as np
from gp_rhat import load_sets
from cs2_impact import covs, gls, CMS_KNEE
from common import ALICE_KNEE
sets = load_sets(); rh = json.load(open("rhat_results.json"))
scan = {}
for name in ["CMS", "ALICE I", "ALICE II", "ALICE VI", "ALICE VII", "ALICE VIII", "ALICE IX", "ALICE V", "ALICE III"]:
    d = sets[name]; r = rh[name]["rbf"]["rhat"]
    nk, sk = CMS_KNEE["drawn"] if name == "CMS" else ALICE_KNEE[name.split()[1]]
    xmins = [1.10, 1.12, 1.13, 1.14, 1.15, 1.16] if name == "CMS" else [1.00, 1.04, 1.06, 1.08, 1.10]
    scan[name] = {}
    print(f"\n{name} (knee {nk}, r_hat {r:.3f})")
    for xm in xmins:
        m = d["x"] > xm - 1e-9
        if m.sum() < 5: continue
        x, y, s = d["x"][m], d["y"][m], d["s"][m]
        C = covs(x, s, r); row = {}
        line = f"  x>={xm:.2f} n={m.sum():2d} |"
        for lab in ("diag_tot", "unc_only", "corr_full", "corr_rbf_0.05", "corr_rbf_0.1"):
            c, sig, chi2, ndf = gls(x, y, C[lab], nk, sk)
            row[lab] = (c, sig, chi2, ndf)
            line += f" {lab[:9]:9s} {c:.3f}±{sig:.3f} ({chi2/ndf:5.1f}) |"
        scan[name][xm] = row
        print(line)
json.dump({k: {str(a): b for a, b in v.items()} for k, v in scan.items()}, open("range_scan.json", "w"))
