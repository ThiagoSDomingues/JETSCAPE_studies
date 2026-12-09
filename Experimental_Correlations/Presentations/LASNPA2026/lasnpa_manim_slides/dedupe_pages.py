"""Drop PDF pages identical to the previous page (a slide step that adds nothing visible).
usage: python dedupe_pages.py in.pdf -> prints the qpdf page list to keep"""
import sys, subprocess, tempfile, glob, os
import numpy as np
from PIL import Image
pdf = sys.argv[1]
with tempfile.TemporaryDirectory() as d:
    subprocess.run(["pdftoppm", "-r", "30", "-png", pdf, f"{d}/p"], check=True)
    fs = sorted(glob.glob(f"{d}/p-*.png"))
    keep, prev = [], None
    for i, f in enumerate(fs, 1):
        a = np.asarray(Image.open(f).convert("L"), dtype=float)
        if prev is None or np.abs(a - prev).max() > 8:
            keep.append(i)
        prev = a
print(",".join(map(str, keep)))
print(f"kept {len(keep)} of {len(fs)}", file=sys.stderr)
