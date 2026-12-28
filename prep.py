import os,io,time,json,tarfile,urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageOps
Image.MAX_IMAGE_PIXELS=None; B=os.environ['BASE']
def get(u,n=5):
    for t in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=300).read()
        except Exception as e: x=e; time.sleep(4*(t+1))
    raise x
def f(a):
    i,b=a
    try:
        im=Image.open(io.BytesIO(b)); im=ImageOps.exif_transpose(im); W,H=im.size; al=0
        if max(W,H)>3000: im.thumbnail((3000,3000))
        if im.mode in('RGBA','LA','P'):
            im=im.convert('RGBA'); a=np.asarray(im)[:,:,3]; al=float((a<128).mean()); w=Image.new('RGBA',im.size,'white'); w.alpha_composite(im); im=w
        im=im.convert('RGB'); im.thumbnail((360,360),Image.LANCZOS); im.save('t/%s.jpg'%i,quality=84); return [i,0,W,H,round(al,3),len(b)]
    except Exception as e: return [i,0,0,0,0,0]
if __name__=='__main__':
    for _ in range(300):
        L=get(B+'/list.txt?%d'%time.time()).decode().split('\n')
        if L[0][:3]!='tar': break
        print(L[0],flush=True); time.sleep(40)
    L=[l.split() for l in L if l.strip()]; T={l[0]:int(l[1]) for l in L}; os.makedirs('t',exist_ok=True); print(len(L),flush=True); M={}
    with ProcessPoolExecutor() as p:
        for k in range((len(L)+199)//200):
            z=tarfile.open(fileobj=io.BytesIO(get(B+'/p%03d.tar'%k))); fs=[(os.path.basename(m.name),z.extractfile(m).read()) for m in z if m.isfile()]
            for r in p.map(f,fs,chunksize=5): r[1]=T.get(r[0],0); r.append(k); M[r[0]]=r
            print(k,len(M),flush=True)
    json.dump([M.get(l[0],[l[0],int(l[1]),0,0,0,0,-1]) for l in L],open('meta.json','w')); print(sum(1 for m in M.values() if not m[2]),'bad',len(L)-len(M),'net')
