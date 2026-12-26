import sys,os,io,time,urllib.request
import numpy as np, onnxruntime as ort
from scipy import ndimage as nd
from PIL import Image,ImageFilter,ImageOps
Image.MAX_IMAGE_PIXELS=None
B=os.environ['BASE']; n,m=int(sys.argv[1]),int(sys.argv[2]); os.makedirs('out',exist_ok=True)
def get(u):
    for t in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read()
        except Exception as e: x=e; time.sleep(3*(t+1))
    raise x
S=ort.InferenceSession('model.onnx',providers=['CPUExecutionProvider']); I=S.get_inputs()[0].name
img=lambda a: Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8))
def mask(rgb):
    x=np.asarray(rgb.resize((1024,1024),Image.LANCZOS),dtype=np.float32)/255
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    y=S.run(None,{I:x.transpose(2,0,1)[None]})[0][0,0]; y=1/(1+np.exp(-y))
    return np.asarray(img(y).resize(rgb.size,Image.LANCZOS),dtype=np.float32)/255
def work(i):
    g=ImageOps.exif_transpose(Image.open(io.BytesIO(get(B+'/src/%s'%i)))).convert('RGBA')
    A0=np.asarray(g)[:,:,3]; own=(A0<30).mean()>.03 and (np.concatenate([A0[0],A0[-1],A0[:,0],A0[:,-1]])<30).mean()>.5
    w=Image.new('RGBA',g.size,'white'); w.alpha_composite(g); rgb=w.convert('RGB'); a=np.asarray(rgb)
    r=a.max((1,2)); t=0
    while t<len(r)//3 and r[t]<22: t+=1
    b=0
    while b<len(r)//3 and r[-1-b]<22: b+=1
    if t>len(r)*.05 and b>len(r)*.05 and a[t+4:len(r)-b-4,:3].min()>200: rgb=rgb.crop((0,t+2,rgb.size[0],len(r)-b-2)); g=g.crop((0,t+2,g.size[0],len(r)-b-2)); own=False
    if max(rgb.size)>1500: rgb.thumbnail((1500,1500),Image.LANCZOS); g=g.resize(rgb.size,Image.LANCZOS)
    W,H=rgb.size; R=np.asarray(rgb,dtype=np.float32); mn=R.min(2); st=R.max(2)-mn
    if own: al=np.asarray(g)[:,:,3].astype(np.float32)/255; k='SVOY'; F=np.asarray(g)[:,:,:3].astype(np.float32); note=''
    else:
        l=(mn>=243)&(st<10); lab,q=nd.label(l); e=np.unique(np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])); bg=np.isin(lab,e[e>0]); ca=1-bg.astype(np.float32); o=ca>.5; fr=np.concatenate([bg[0],bg[-1],bg[:,0],bg[:,-1]]).mean(); note='kr%.2f'%fr
        if o.mean()>.985 or fr<.04: k='KADR'; al=np.ones((H,W),np.float32); F=R
        else:
            A=None;iou=-1;ar=0
            for pad in (0,.12,.35):
                if pad: p=int(max(W,H)*pad); z=Image.new('RGB',(W+2*p,H+2*p),'white'); z.paste(rgb,(p,p)); M=mask(z)[p:p+H,p:p+W]
                else: M=mask(rgb)
                P=M>.5; q=(o&P).sum()/max(1,(o|P).sum())
                if q>iou: iou=q;A=M;ar=P.sum()/max(1,o.sum())
                if iou>.8: break
            note+=' iou%.3f ar%.2f'%(iou,ar)
            if iou>.5 and .4<ar<1.7:
                al=np.clip((A-.5)*2.2+.5,0,1); s=max(4,int(max(W,H)*.012)); near=nd.uniform_filter((A>.5).astype(np.float32),2*s+1)>.002
                keep=o&((mn<140)|(st>24))&near; al=np.maximum(al,nd.gaussian_filter(keep.astype(np.float32),.5)*keep); k='AI'
            else: al=nd.gaussian_filter(nd.binary_erosion(o,iterations=1).astype(np.float32),.6); k='PRAVILO'
            lab,q=nd.label(al>.3)
            if q>1:
                s=np.asarray(nd.sum(np.ones_like(al),lab,range(1,q+1))); al=al.copy(); al[np.isin(lab,1+np.nonzero(s<max(30,al.size*.0002))[0])]=0
            al=np.asarray(img(al).filter(ImageFilter.GaussianBlur(.5)),dtype=np.float32)/255
            e=(al>.02)&(al<.98); q=np.clip(al,.2,1)[...,None]; F=np.where(e[...,None],np.clip((R-255*(1-q))/q,0,255),R)
    x=Image.fromarray(np.dstack([F,al*255]).round().astype(np.uint8),'RGBA')
    if k!='KADR':
        ys=np.nonzero((al>.1).any(1))[0]; xs=np.nonzero((al>.1).any(0))[0]; y0,y1,x0,x1=ys[0],ys[-1]+1,xs[0],xs[-1]+1; p=int(max(y1-y0,x1-x0)*.02)+2
        c=x.crop((x0,y0,x1,y1)); x=Image.new('RGBA',(c.size[0]+2*p,c.size[1]+2*p),(255,255,255,0)); x.paste(c,(p,p))
    x.save('out/%s.webp'%i,'WEBP',quality=88,alpha_quality=95,method=5); return '%s %s %dx%d'%(k,note,*x.size)
L=open('ids.txt').read().split()
with open('out/log%d.txt'%n,'w') as f:
    for q in range(n,len(L),m):
        t=time.time()
        try: r=work(L[q])
        except Exception as e: r='OSHIBKA '+repr(e)[:90].replace(B,'')
        f.write('%d %s %s %.0fs\n'%(q,L[q],r,time.time()-t)); f.flush()
