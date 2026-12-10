import sys, pymupdf, collections
pg = pymupdf.open(sys.argv[1])[0]
segs=[]
for d in pg.get_drawings():
    if d['type']=='s' and d.get('color')==(0.0,0.0,0.0) and len(d['items'])==1 and d['items'][0][0]=='l':
        a,b=d['items'][0][1],d['items'][0][2]
        segs.append((round(a.x,2),round(a.y,2),round(b.x,2),round(b.y,2), round(d.get('width') or 0,2)))
# group by orientation and length
for s in segs: 
    L=((s[0]-s[2])**2+(s[1]-s[3])**2)**.5
    print(s, round(L,2))
