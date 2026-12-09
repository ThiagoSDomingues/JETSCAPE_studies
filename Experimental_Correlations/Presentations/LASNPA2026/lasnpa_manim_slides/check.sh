#!/bin/bash
# usage: ./check.sh out.png Scene1 Scene2 ...  -> contact sheet of the last frame of every slide
cd "$(dirname "$0")"
OUT=$1; shift
manim-slides convert "$@" /tmp/claude-0/-home-claude/e5cc0617-7074-5aec-a2ff-07bd7e4f8a3f/scratchpad/chk.pdf -cresolution=60 > /dev/null 2>&1
S=/tmp/claude-0/-home-claude/e5cc0617-7074-5aec-a2ff-07bd7e4f8a3f/scratchpad
rm -f $S/c-*.png; pdftoppm -r 45 -png $S/chk.pdf $S/c
python3 - "$OUT" <<'P'
import sys, glob
from PIL import Image
S='/tmp/claude-0/-home-claude/e5cc0617-7074-5aec-a2ff-07bd7e4f8a3f/scratchpad/'
fs=sorted(glob.glob(S+'c-*.png')); ims=[Image.open(f).convert('RGB') for f in fs]
w=480; ims=[im.resize((w,int(w*im.height/im.width))) for im in ims]; h=ims[0].height; c=3; r=-(-len(ims)//c)
sheet=Image.new('RGB',(w*c,h*r),'white')
for k,im in enumerate(ims): sheet.paste(im,((k%c)*w,(k//c)*h))
sheet.save(S+sys.argv[1]); print(len(ims),'slides')
P
