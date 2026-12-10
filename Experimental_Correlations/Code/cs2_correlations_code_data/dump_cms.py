import sys, pymupdf, numpy as np
pg = pymupdf.open(sys.argv[1])[0]
dr = pg.get_drawings()
for d in dr:
    if d['type']=='s' and len(d['items'])==49:
        pts=[]
        for it in d['items']:
            if it[0]=='l': pts.append((round(it[1].x,2),round(it[1].y,2),round(it[2].x,2),round(it[2].y,2)))
        print("AXIS", pts[:60]); print()
mk=[d for d in dr if d['type']=='f' and d.get('fill')==(1.0,0.0,0.0) and len(d['items'])==2]
print("markers", [ (round(d['rect'].x0,2),round(d['rect'].x1,2),round(d['rect'].y0,2),round(d['rect'].y1,2)) for d in mk][:5])
band=[d for d in dr if d['type']=='f' and d.get('fill')==(1.0,0.0,0.0) and len(d['items'])==87][0]
print("band opacity", band.get('fill_opacity'), band['items'][0][0], len(band['items']))
