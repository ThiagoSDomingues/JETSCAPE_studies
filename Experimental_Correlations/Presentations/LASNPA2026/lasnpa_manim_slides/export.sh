#!/bin/bash
# Export the rendered slides: offline single-file HTML, Indico PDF (+ Beamer backups), PowerPoint.
set -e
cd "$(dirname "$0")"
SC="S01Title S02Motivation S03ErrorBars S04Extreme S05Problem S06Idea S07GP S08Proof S09Results S10Summary"
ALL="$SC S11Backup"     # HTML and PPTX: main talk + static backup slides
[ -d revealjs/package ] || (mkdir -p revealjs && cd revealjs && npm pack reveal.js@6.0.1 --silent && tar xzf reveal.js-6.0.1.tgz)
mkdir -p out
manim-slides convert $ALL out/raw.html --one-file -ccdn_url="$PWD/revealjs/package" -creveal_theme=white \
  -cbackground_color=white -ctitle="Correlated uncertainties - LASNPA 2026" -cprogress=false -ccontrols=false
python3 make_offline.py out/raw.html out/lasnpa2026_correlations.html && rm out/raw.html
manim-slides convert $SC out/main.pdf -cresolution=304.8          # pages 16 cm x 9 cm, like Beamer
# PDF: drop steps that add nothing visible, then append the vector backup slides (backup/backup.pdf, B1..Bn)
KEEP=$(python3 dedupe_pages.py out/main.pdf)
qpdf --empty --pages out/main.pdf $KEEP backup/backup.pdf -- out/lasnpa2026_correlations.pdf || true
rm -f out/main.pdf
manim-slides convert $ALL out/lasnpa2026_correlations.pptx -cwidth=1920 -cheight=1080
