"""Convert the percent-format sources in tools/notebook_sources/ into executed
notebooks in tutorials/.   Usage:  python tools/build_notebooks.py [name ...]"""
import pathlib
import re
import sys

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "tools" / "notebook_sources"
OUT = ROOT / "tutorials"


def to_notebook(text):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for block in re.split(r"^# %%", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        if head.strip().startswith("[markdown]"):
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.strip("\n").splitlines()]
            nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
    return nb


def main(names):
    files = sorted(SRC.glob("*.py"))
    if names:
        files = [f for f in files if any(n in f.stem for n in names)]
    for f in files:
        nb = to_notebook(f.read_text())
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
        nbformat.write(nb, OUT / f"{f.stem}.ipynb")
        print("built", f.stem)


if __name__ == "__main__":
    main(sys.argv[1:])
