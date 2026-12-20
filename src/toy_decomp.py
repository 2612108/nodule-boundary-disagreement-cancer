"""Toy check of the proposed radial/structural split of reader disagreement (synthetic shapes only, no patient data)."""
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter as G
s=pd.read_csv('/path/to/project/raw/LIDC-annot-NLST501-series.csv');t=s.reconthickness.astype(float)
print('thickness',len(t),'>=2mm',(t>=2).sum(),'<1.5',(t<1.5).sum(),t.value_counts().head(6).to_dict())
n=64;z,y,x=np.mgrid[:n,:n,:n].astype(float);c=31.5;R=np.sqrt((z-c)**2+(y-c)**2+(x-c)**2)
ball=lambda r:R<=r
tail=(np.hypot(z-c,y-c)<=2)&(x>c)&(x<c+19)
ell=lambda a:((z-c)/(1.8*a))**2+((y-c)/a)**2+((x-c)/a)**2<=1
S={'concentric':[ball(r) for r in (8,9,10,11)],'tail 2/4':[ball(9),ball(9),ball(9)|tail,ball(9)|tail],'concentric ellipsoid':[ell(a) for a in (6,7,8,9)]}
for k,Y in S.items():
  yb=np.mean(Y,0);d=4*yb*(1-yb);m=d>0
  nest=all((Y[i]&~Y[i+1]).sum()==0 for i in range(3))
  for sg in (1.,2.):
    g=np.stack([np.stack(np.gradient(G(y_.astype(float),sg)),-1) for y_ in Y]);nm=np.linalg.norm(g,axis=-1)
    u=g/(nm[...,None]+1e-6);psi=1-np.linalg.norm(u.mean(0),axis=-1)
    print(k,'nested',nest,'sigma',sg,'mean angular dispersion',round(psi[m].mean(),3),'| reader normals with |grad|<0.01:',round((nm[:,m]<.01).mean(),3))
  rng=np.random.RandomState(0);v=rng.normal(size=(1500,3));v/=np.linalg.norm(v,axis=1,keepdims=True);r=np.arange(0,28,.25)
  P=np.rint(c+v[:,None]*r[None,:,None]).astype(int).clip(0,n-1)
  rad=np.stack([(y_[P[...,0],P[...,1],P[...,2]]*r).max(1) for y_ in Y]);sd=rad.std(0)
  print('   boundary SD over directions: mean',round(sd.mean(),2),'max',round(sd.max(),2),'CV',round(sd.std()/sd.mean(),2))
