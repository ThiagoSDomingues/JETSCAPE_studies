#!/bin/bash
# Render all scenes (720p30) with manim-slides.
cd "$(dirname "$0")"
SCENES="S01Title S02Motivation S03ErrorBars S04Extreme S05Problem S06Idea S07GP S08Proof S09Results S10Summary S11Backup"
for S in ${@:-$SCENES}; do
  manim-slides render --quality ${Q:-m} --disable_caching ${MEDIA:+--media_dir $MEDIA} talk.py $S > logs/$S.txt 2>&1 && [ -f slides/$S.json ] && echo "$S ok" || { echo "$S FAILED"; tail -15 logs/$S.txt; }
done
