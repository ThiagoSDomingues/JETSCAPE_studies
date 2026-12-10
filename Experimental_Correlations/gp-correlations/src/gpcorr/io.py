"""Readers for common data formats."""
from __future__ import annotations

import csv

import numpy as np

__all__ = ["read_hepdata_csv", "rounding_sigma"]


def rounding_sigma(values_as_text):
    """RMS error from rounding printed values: (last digit) / sqrt(12).

    Values printed with few decimals carry an uncorrelated rounding error that
    can matter when statistical errors are tiny (or printed as 0).
    """
    out = []
    for s in values_as_text:
        s = s.strip().lower()
        mant = s.split("e")[0]
        exp = int(s.split("e")[1]) if "e" in s else 0
        dec = len(mant.split(".")[1]) if "." in mant else 0
        out.append(10.0 ** (exp - dec) / np.sqrt(12))
    return np.array(out)


def read_hepdata_csv(path, x_col=0, y_col=None):
    """Read one table exported from HEPData as CSV.

    Returns a dict with ``x``, ``y``, ``stat``, ``sys`` (symmetrized:
    average of |+| and |-|, summed in quadrature over several stat/sys
    columns), ``rounding`` (rounding error of the printed y values) and
    ``columns`` (the header). Only the first table in the file is read.

    Parameters
    ----------
    x_col : int
        Column index of x (the bin centre).
    y_col : int, optional
        Column index of y. Default: the first column after the x LOW/HIGH
        columns that is not an error column.
    """
    header, rows, raw_y = None, [], []
    with open(path, newline="") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                if header is not None and rows and not line.strip():
                    break                       # end of first table
                continue
            cells = next(csv.reader([line]))
            if header is None:
                header = [c.strip() for c in cells]
                continue
            rows.append(cells)
    if header is None or not rows:
        raise ValueError(f"no table found in {path}")
    low = [h.lower() for h in header]
    is_err = [("stat" in h) or ("sys" in h) or h.startswith("err") or h in ("+", "-") for h in low]
    if y_col is None:
        y_col = next(i for i, h in enumerate(low)
                     if i != x_col and not is_err[i] and not h.endswith(" low") and not h.endswith(" high"))
    num = np.array([[float(c) if c.strip() not in ("", "-") else np.nan for c in r] for r in rows])

    def sym(kind):
        cols = [i for i, h in enumerate(low) if kind in h]
        if not cols:
            return np.zeros(len(num))
        # pair "+" and "-" columns of the same source; symmetrize each pair, add pairs in quadrature
        tot = np.zeros(len(num))
        i = 0
        while i < len(cols):
            c = cols[i]
            if low[c].endswith("+") and i + 1 < len(cols) and low[cols[i + 1]].endswith("-"):
                e = 0.5 * (np.abs(num[:, c]) + np.abs(num[:, cols[i + 1]]))
                i += 2
            else:
                e = np.abs(num[:, c])
                i += 1
            tot += np.nan_to_num(e) ** 2
        return np.sqrt(tot)

    return dict(x=num[:, x_col], y=num[:, y_col], stat=sym("stat"), sys=sym("sys"),
                rounding=rounding_sigma([r[y_col] for r in rows]), columns=header)
