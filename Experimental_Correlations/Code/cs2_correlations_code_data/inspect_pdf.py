import sys, collections, pymupdf
doc = pymupdf.open(sys.argv[1]); pg = doc[0]
dr = pg.get_drawings()
print("n drawings", len(dr))
c = collections.Counter()
for d in dr:
    key = (d['type'], tuple(round(v,2) for v in (d.get('fill') or ())), tuple(round(v,2) for v in (d.get('color') or ())), len(d['items']))
    c[key] += 1
for k, v in c.most_common(40): print(v, k)
# text with positions (axis labels)
for b in pg.get_text("dict")["blocks"]:
    for l in b.get("lines", []):
        for s in l["spans"]:
            t = s["text"].strip()
            if t: print("TXT", repr(t), [round(x,1) for x in s["bbox"]])
