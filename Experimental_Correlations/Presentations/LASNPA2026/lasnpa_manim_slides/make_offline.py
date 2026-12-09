"""Make a fully self-contained presentation HTML (no internet, no extra files).

manim-slides --one-file already embeds the videos; this inlines the reveal.js CSS/JS that it
references from a local copy (fetched from the npm registry), and sets a white background.
usage: python make_offline.py in.html out.html
"""
import re, sys, os

src, dst = sys.argv[1], sys.argv[2]
html = open(src, encoding="utf-8").read()
# drop the commented-out template references
html = re.sub(r"<!--.*?-->", "", html, flags=re.S)


def inline_css(m):
    path = m.group(1)
    if not os.path.exists(path):
        return ""
    return "<style>\n" + open(path, encoding="utf-8").read() + "\n</style>"


def inline_js(m):
    path = m.group(1)
    if not os.path.exists(path):
        return ""
    code = open(path, encoding="utf-8").read().replace("</script", "<\\/script")
    return "<script>\n" + code + "\n</script>"


html = re.sub(r'<link rel="stylesheet" href="(/[^"]+)"\s*/?>', inline_css, html)
html = re.sub(r'<script src="(/[^"]+)"></script>', inline_js, html)
left = re.findall(r'(?:href|src)="(/home/[^"]+)"', html)
assert not left, f"local references left: {left}"
open(dst, "w", encoding="utf-8").write(html)
print(f"{dst}: {os.path.getsize(dst) / 1e6:.1f} MB")
