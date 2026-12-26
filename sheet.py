import os,io,glob,urllib.request
from PIL import Image,ImageDraw
B=os.environ['BASE']; L=sorted(sum([open(f).read().splitlines() for f in glob.glob('out/log*.txt')],[]),key=lambda l:(int(l.split()[1]),int(l.split()[0])))
open('out/log.txt','w').write('\n'.join('%d %s'%x for x in enumerate(L))+'\n'); C,Rw,S=12,8,150; os.makedirs('sheets',exist_ok=True)
K=[(x,l) for x,l in enumerate(L) if os.path.exists('out/%s.webp'%l.split()[0])]
for k in range(0,len(K),C*Rw//2):
    u=Image.new('RGB',(C*S,Rw*S),(32,74,112)); d=ImageDraw.Draw(u)
    for q,(x,l) in enumerate(K[k:k+C*Rw//2]):
        i=l.split()[0]
        for t in (0,1):
            try: s=Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(B+'/cur/%s.webp'%i,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read()) if not t else 'out/%s.webp'%i).convert('RGBA')
            except Exception: continue
            s.thumbnail((S-6,S-6)); y=q*2+t; X,Y=y%C*S+3,y//C*S+3; u.paste(s,(X,Y),s)
            if not t: d.rectangle((X-3,Y-3,X+26,Y+9),fill='yellow'); d.text((X-2,Y-3),str(x),fill='black')
    u.save('sheets/s%03d.jpg'%(k//(C*Rw//2)),quality=85)
