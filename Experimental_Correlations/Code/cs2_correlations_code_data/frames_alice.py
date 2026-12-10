import sys, pymupdf, numpy as np, collections
pg = pymupdf.open(sys.argv[1])[0]
dr = pg.get_drawings()
for d in dr:
    if d['type']=='s' and d.get('color')==(0.0,0.0,0.0) and len(d['items'])==4:
        print("FRAME", [round(v,2) for v in d['rect']])
ticks=collections.defaultdict(list)
for d in dr:
    if d['type']=='s' and d.get('color')==(0.0,0.0,0.0) and len(d['items'])==1 and d['items'][0][0]=='l':
        a,b=d['items'][0][1],d['items'][0][2]
        L=round(((a.x-b.x)**2+(a.y-b.y)**2)**.5,2)
        if a.y==b.y: ticks[('H',L)].append((round(min(a.x,b.x),2),round(a.y,2)))
        elif a.x==b.x: ticks[('V',L)].append((round(a.x,2),round(min(a.y,b.y),2)))
for k,v in sorted(ticks.items(), key=lambda kv:-len(kv[1])):
    if len(v)>3: print(k, len(v), sorted(set(v))[:80])
