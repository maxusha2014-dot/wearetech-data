import os,io,sys,urllib.request
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
B=os.environ['BASE']; L=[l.split() for l in open('g/log.txt')]
KEEP={268,388,389,390,395,794,808,897,898,899,976,1013,1014,1019,1020,1025,1087,1162,1189,1201,1203,1255,1307,1328,1329,1345,1346,1354,1355,1363,1366,1039}
MON={801,1029,1030,1032,1033,1034,1035,1160,785,781}
def lap(x): return x<766 and not 27<=x<=34 or 1281<=x<=1293 or x>=1428
D=[]; os.makedirs('o',exist_ok=True); lg=open('fix.txt','w')
for l in L:
    x,i=int(l[0]),l[1]; f='g/f/%s.webp'%i
    if x in KEEP or not os.path.exists(f): continue
    im=Image.open(f).convert('RGBA'); a=np.asarray(im).copy(); al=a[:,:,3]; ch=0
    if x==1028:
        lb,n=nd.label(al>60); s=nd.sum(np.ones_like(al),lb,range(1,n+1)); a[lb!=1+int(np.argmax(s)),3]=0; ch=1
    if lap(x) or x in MON:
        s=al>150; h=nd.binary_fill_holes(s)&~s
        if h.sum()>a.shape[0]*a.shape[1]*.0002:
            c=np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(B+'/cur/%s.webp'%i,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read())).convert('RGBA'))
            if c.shape==a.shape:
                lb,n=nd.label(h); ok=nd.mean(c[:,:,3]>180,lb,range(1,n+1)); z=np.isin(lb,1+np.nonzero(np.asarray(ok)>.8)[0])
                if z.any(): z=nd.binary_dilation(z,iterations=3)&(c[:,:,3]>200)&nd.binary_erosion(nd.binary_fill_holes(s),iterations=2); a[z]=c[z]; a[z,3]=255; ch=1
    if ch: Image.fromarray(a,'RGBA').save('o/%s.webp'%i,'WEBP',quality=90,alpha_quality=95,method=5); D.append((x,i)); lg.write('%d %s\n'%(x,i))
    else: os.link(f,'o/%s.webp'%i)
C,S=14,128; os.makedirs('s2',exist_ok=True)
for k in range(0,len(D),C*9):
    u=Image.new('RGB',(C*S,9*S),(196,70,150)); d=ImageDraw.Draw(u)
    for q,(x,i) in enumerate(D[k:k+C*9]):
        s=Image.open('o/%s.webp'%i).convert('RGBA'); s.thumbnail((S-6,S-6)); X,Y=q%C*S+3,q//C*S+3; u.paste(s,(X,Y),s); d.text((X,Y-3),str(x),fill='yellow')
    u.save('s2/%02d.jpg'%(k//(C*9)),quality=88)
print(len(D),len(os.listdir('o')))
