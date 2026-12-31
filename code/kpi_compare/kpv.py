"""KPI-NeRF-style per-scene fit, fast form: volume rendering of density + spectral-subspace coefficients on 24 depth planes
(each view sees each plane shifted by its parallax, so whole views are rendered at once). Poses given. Tonemapped loss as in the paper."""
import os
import numpy as np,torch,torch.nn.functional as Fn,time,sys
import scipy.ndimage as ndi
from syn import B,OFF,scene
from base import derr,mapd
torch.set_num_threads(1)
def fit(y,F,pm,T=60,z0=-3.5,z1=6.5,S=24,G=32,lr=.05,b0=-1.,tv=1e-3,nv=2,seed=0):
    torch.manual_seed(seed);H,W=F.shape;y=torch.tensor(y.astype("f4"));lev=y.mean(0)[torch.tensor(F)].median();y=y/lev;Bt=torch.tensor(np.linalg.qr(B)[0].astype("f4"));Bt=Bt*torch.sign(Bt[:,:1].sum(0)+1e-9)
    mk=torch.tensor(ndi.binary_dilation(F,iterations=5).astype("f4"));c0=torch.einsum("vk,vhw->khw",Bt,y).clone();sg=torch.zeros(S,1,G,G);re=torch.zeros(S,6,G,G);P=[c0,sg,re]
    for p in P: p.requires_grad_(True)
    opt=torch.optim.Adam([dict(params=[c0],lr=lr*.3,b=lr*.3),dict(params=[sg],lr=lr,b=lr),dict(params=[re],lr=lr*.3,b=lr*.3)]);zs=torch.linspace(z1,z0,S);dz=(z1-z0)/S;gy,gx=torch.meshgrid(torch.arange(H)+.5,torch.arange(W)+.5,indexing="ij");base=torch.stack([gx/W*2-1,gy/H*2-1],-1)
    up=lambda t:Fn.interpolate(t,size=(H,W),mode="bilinear",align_corners=False);t0=time.time();k=0;L=[]
    def rend(off):
        a=1-torch.exp(-Fn.softplus(up(sg)*10+b0)*dz*2);V=torch.cat([a,c0[None]+up(re)],1);g=base[None]-torch.stack([zs*pm*off[1]/W*2,zs*pm*off[0]/H*2],-1)[:,None,None]
        V=Fn.grid_sample(V,g,align_corners=False,padding_mode="border",mode="bicubic");a=V[:,0].clamp(0,1);T_=torch.cumprod(torch.cat([torch.ones(1,H,W),1-a[:-1]+1e-7]),0);w=a*T_;w=torch.cat([w[:-1],1-w[:-1].sum(0,keepdim=True)]);return (w[:,None]*V[:,1:]).sum(0),(w*zs[:,None,None]).sum(0)
    while time.time()-t0<T:
        f=(time.time()-t0)/T
        for q in opt.param_groups: q["lr"]=q["b"]*.05**f
        opt.zero_grad();l=0
        for v in torch.randperm(36)[:nv]:
            c,_=rend(OFF[v]);h=(c*Bt[v][:,None,None]).sum(0);l=l+((((h-y[v])/(h.detach().abs()+.03))**2)*mk).sum()/mk.sum()/nv
        r=l+tv*((sg[:,:,1:]-sg[:,:,:-1])**2).mean()*100+tv*((sg[:,:,:,1:]-sg[:,:,:,:-1])**2).mean()*100+tv*(re**2).mean()*100
        r.backward();opt.step();L.append(l.item());k+=1
    with torch.no_grad(): c,d=rend((0.,0.))
    return d.numpy(),c.numpy()*float(lev),float(np.sqrt(np.mean(L[-50:]))),k
def job(a):
    s,mul,kw=a;q=scene(s,True,mul=mul);F=q["F"];D,C,e,k=fit(q["y"],F,q["pm"],**kw);return s,mul,kw,k,round(e,4),np.round(derr(D[F],q["h"][F]),2)
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job,[(800002,10.,dict(T=55,**k)) for k in(dict(),dict(lr=.02),dict(b0=1.),dict(lr=.1,tv=1e-2))]): print(*r,flush=True)
