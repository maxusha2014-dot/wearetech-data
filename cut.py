import sys,os,io,time,urllib.request
import numpy as np, onnxruntime as ort
from scipy import ndimage as nd
from PIL import Image,ImageFilter
Image.MAX_IMAGE_PIXELS=None
B=os.environ['BASE']; n,m=int(sys.argv[1]),int(sys.argv[2]); T=set(os.environ.get('IDS','').split())
os.makedirs('out',exist_ok=True)
def get(u):
    for t in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read()
        except Exception as e: x=e; time.sleep(3*(t+1))
    raise x
S=ort.InferenceSession('model.onnx',providers=['CPUExecutionProvider']); I=S.get_inputs()[0].name
def flat(im):
    b=Image.new('RGBA',im.size,'white'); b.alpha_composite(im); return b.convert('RGB')
def sig(im): return np.asarray(im.resize((24,24),Image.BOX),dtype=np.float32)
def img(a): return Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8))
def mask(rgb):
    x=np.asarray(rgb.resize((1024,1024),Image.LANCZOS),dtype=np.float32)/255
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    y=S.run(None,{I:x.transpose(2,0,1)[None]})[0][0,0]; y=1/(1+np.exp(-y))
    return np.asarray(img(y).resize(rgb.size,Image.LANCZOS),dtype=np.float32)/255
def work(i,w):
    c=Image.open(io.BytesIO(get(B+'/cur/%s.webp'%i))).convert('RGBA'); fc=flat(c); W,H=c.size; d=99
    try:
        g=Image.open(io.BytesIO(get(B+'/src/%s'%i))).convert('RGBA'); d=np.abs(sig(flat(g))-sig(fc)).mean()
        if abs(g.size[0]/g.size[1]/(W/H)-1)>.03: d=98
    except Exception as e: pass
    rgb=flat(g.resize((W,H),Image.LANCZOS) if g.size!=(W,H) else g) if d<15 else fc
    ca=np.asarray(c)[:,:,3].astype(np.float32)/255; R=np.asarray(rgb,dtype=np.float32); mn=R.min(2); st=R.max(2)-mn
    A=mask(rgb); o=ca>.5; P=A>.5; iou=(o&P).sum()/max(1,(o|P).sum()); ar=P.sum()/max(1,o.sum())
    note='iou%.3f ar%.2f src%.1f'%(iou,ar,d)
    if o.mean()>.985: return note+' KADR'
    if iou>.6 and .5<ar<1.6:
        a=np.clip((A-.5)*2.2+.5,0,1); keep=(ca>.7)&((mn<140)|(st>60)); a=np.maximum(a,keep*ca); k='AI'
    else:
        a=ca.copy(); l=(mn>=232)&(st<14); lab,q=nd.label(l|(ca<.3)); t=np.unique(lab[ca<.3]); z=np.isin(lab,t[t>0])&(ca>=.3)
        if not int(w): a[z]=0
        k='PRAVILO'
    lab,q=nd.label(a>.3)
    if q>1:
        s=nd.sum(np.ones_like(a),lab,range(1,q+1)); s=np.asarray(s); a[np.isin(lab,1+np.nonzero(s<max(30,a.size*.00006))[0])]=0
    a=np.asarray(img(a).filter(ImageFilter.GaussianBlur(.5)),dtype=np.float32)/255
    e=(a>.02)&(a<.98); q=np.clip(a,.2,1)[...,None]; F=np.where(e[...,None],np.clip((R-255*(1-q))/q,0,255),R)
    Image.fromarray(np.dstack([F,a*255]).round().astype(np.uint8),'RGBA').save('out/%s.webp'%i,'WEBP',quality=88,alpha_quality=95,method=5)
    return note+' '+k+' dif%.4f'%np.abs(a-ca).mean()
L=[l.split() for l in get(B+'/list.txt').decode().splitlines()]
if T: L=[l for l in L if l[0] in T]
with open('out/log%d.txt'%n,'w') as f:
    for i,p,w,_ in L[n::m]:
        t=time.time()
        try: r=work(i,w)
        except Exception as e: r='OSHIBKA '+repr(e)[:90].replace(B,'')
        f.write('%s %s w%s %s %.0fs\n'%(i,p,w,r,time.time()-t)); f.flush()
print('ok')
