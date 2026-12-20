"""Numpy replica of the pasted UGSA-Net v2 decomposition (psi = 1 - |sum g_k| / sum |g_k|, d_tan = d*psi) on its own two demo cases plus extra shapes."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as g1
n=64; z,y,x=np.mgrid[:n,:n,:n].astype(float); R=np.sqrt((z-32)**2+(y-32)**2+(x-32)**2); ball=lambda r,dx=0:np.sqrt((z-32)**2+(y-32)**2+(x-32-dx)**2)<=r
arm=(abs(z-32)<=2.2)&(abs(y-(32+.45*(x-32)))<=2)&(x>=32)&(x<=49)
def grad(a,s):
    out=[]
    for ax in range(3):
        b=a
        for k in range(3): b=g1(b,s,axis=k,order=1 if k==ax else 0,truncate=3,mode='constant')
        out.append(b)
    return np.stack(out)
C={"demo 1: concentric":[ball(r) for r in (6,7.5,9,10.5)],"demo 2: spicule 2/4":[ball(7.5),ball(7.5),ball(7.5)|arm,ball(7.5)|arm],
   "spicule 1/4":[ball(7.5)]*3+[ball(7.5)|arm],"shifted sphere 2 mm (no spicule)":[ball(7.5),ball(7.5),ball(7.5,2),ball(7.5,2)],"concentric, wide 4-13":[ball(r) for r in (4,7,10,13)]}
for k,Y in C.items():
    yb=np.mean(Y,0);d=4*yb*(1-yb);res=[]
    for s in (1.,2.,3.):
        g=np.stack([grad(a.astype(float),s) for a in Y]);den=np.sqrt((g**2).sum(1)+1e-12).sum(0);num=np.sqrt((g.sum(0)**2).sum(0)+1e-12)
        psi=(den>1e-3)*np.clip(1-num/(den+1e-6),0,1);res.append(round(100*(d*psi).sum()/d.sum(),1))
        if s==2 and 'demo 2' in k:
            t=d>0; far=t&(R>11); print('   demo 2, sigma 2: share in spicule beyond 11 mm:',round(100*(d*psi)[far].sum()/d[far].sum(),1),'% ; near body:',round(100*(d*psi)[t&~far].sum()/d[t&~far].sum(),1),'%')
    print(k,'| structural share % at sigma 1/2/3 mm:',res)
