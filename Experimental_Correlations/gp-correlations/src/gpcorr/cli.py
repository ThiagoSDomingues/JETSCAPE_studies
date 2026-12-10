"""Command-line interface:  gpcorr data.csv --x cent_mid --y value --sigma err"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _read_table(path):
    import csv
    with open(path, newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    rd = csv.reader(lines)
    header = [h.strip() for h in next(rd)]
    data = np.array([[float(c) for c in row] for row in rd])
    return {h: data[:, i] for i, h in enumerate(header)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpcorr", description="Infer the uncorrelated fraction r of experimental "
                                 "errors with a Gaussian process.")
    ap.add_argument("file", help="CSV file with a header row (lines starting with # are skipped)")
    ap.add_argument("--hepdata", action="store_true",
                    help="file is a HEPData CSV export: uses x, y, sys as sigma and stat (+rounding) as sigma_known")
    ap.add_argument("--x", help="column with the smooth variable")
    ap.add_argument("--y", help="column with the measured values")
    ap.add_argument("--sigma", help="column with the errors of unknown correlation")
    ap.add_argument("--sigma-known", help="column with known uncorrelated errors (e.g. statistical)")
    ap.add_argument("--kernel", default="rbf", choices=["rbf", "matern52", "matern32"])
    ap.add_argument("--transform", default="identity", choices=["identity", "sqrt", "log"],
                    help="transform applied to x before fitting")
    ap.add_argument("--log-y", action="store_true", help="fit ln(y) with relative errors")
    ap.add_argument("--plot", metavar="PNG", help="save the diagnostic figure")
    ap.add_argument("--calibrate", action="store_true", help="run closure tests (slower)")
    ap.add_argument("--json", metavar="OUT", help="write the results as JSON")
    a = ap.parse_args(argv)

    from . import infer_r, calibrate, read_hepdata_csv
    if a.hepdata:
        d = read_hepdata_csv(a.file)
        x, y, sigma = d["x"], d["y"], d["sys"]
        known = np.sqrt(d["stat"] ** 2 + d["rounding"] ** 2)
    else:
        if not (a.x and a.y and a.sigma):
            ap.error("--x, --y and --sigma are required (or use --hepdata)")
        t = _read_table(a.file)
        try:
            x, y, sigma = t[a.x], t[a.y], t[a.sigma]
            known = t[a.sigma_known] if a.sigma_known else None
        except KeyError as e:
            ap.error(f"column {e} not found; available: {list(t)}")
    res = infer_r(x, y, sigma, sigma_known=known, kernel=a.kernel, x_transform=a.transform, log_y=a.log_y)
    print(res.summary())
    out = dict(rhat=res.rhat, interval68=res.interval68, interval95=res.interval95,
               length_scale=res.length_scale, n=res.n, warnings=res.warnings())
    if a.calibrate:
        cal = calibrate(res)
        print(cal.summary())
        out["calibration"] = {s: cal.compatible[s] for s in cal.shapes}
    if a.plot:
        res.plot(xlabel=a.x or "x", ylabel=a.y or "y").savefig(a.plot, dpi=150, bbox_inches="tight")
        print(f"figure written to {a.plot}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
