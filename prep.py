import os,io,time,json,urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageOps
Image.MAX_IMAGE_PIXELS=None; B=os.environ['BASE']
def get(u,n=4):
    for t in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read()
        except Exception as e: x=e; time.sleep(2*(t+1))
    raise x
L=None
for _ in range(200):
    try: L=get(B+'/list.txt',1).decode().split('\n'); break
    except Exception: time.sleep(30)
L=[l.split() for l in L if l.strip()]; os.makedirs('t',exist_ok=True); print(len(L),flush=True)
def f(l):
    i=l[0]
    try:
        b=get(B+'/src/'+i); im=Image.open(io.BytesIO(b)); im=ImageOps.exif_transpose(im); W,H=im.size; al=0
        if im.mode in('RGBA','LA','P'):
            im=im.convert('RGBA'); a=np.asarray(im)[:,:,3]; al=float((a<128).mean()); w=Image.new('RGBA',im.size,'white'); w.alpha_composite(im); im=w
        im=im.convert('RGB'); im.thumbnail((360,360),Image.LANCZOS); im.save('t/%s.jpg'%i,quality=84); return [i,int(l[1]),W,H,round(al,3),len(b)]
    except Exception as e: return [i,int(l[1]),0,0,0,0]
with ThreadPoolExecutor(6) as p: M=list(p.map(f,L))
json.dump(M,open('meta.json','w')); print(sum(1 for m in M if not m[2]),'bad')
