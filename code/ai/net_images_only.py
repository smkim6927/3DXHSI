import os;os.environ["OMP_NUM_THREADS"]="4"
import numpy as np,torch,torch.nn as nn,torch.nn.functional as Fn
from base import mapd,A,vis,wl
torch.set_num_threads(4)
b=np.load("/root/ai/best.npz");DL,SL=float(b["dl"]),float(b["sl"])
from real_capture import smooth_inverse
INV=smooth_inverse(A,SL)[::2].astype("f4");V2=vis[::2]
def inp(y,ne,F,pm):
    """channels: map(mm), raw normal equations, mask, mean, 36 lens values. ne is (row,col num; row,col den; cross)"""
    den,s,d=mapd(ne,F,DL);m=np.zeros(F.shape,"f4");m[F]=(d-np.median(d))/pm
    a=(ne/s).astype("f4")*F;q=np.stack([m,np.tanh(a[0]/pm/4),np.tanh(a[1]/pm/4),np.log1p(a[2]),np.log1p(a[3]),F.astype("f4"),np.full(F.shape,pm*50,"f4")])
    if os.environ.get('RAW'): q[:5]=0
    lev=max(float(np.median(y.mean(0)[F])),.02);return np.concatenate([q,y.astype("f4")/lev]),m
def cb(i,o,s=1): return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.GroupNorm(8,o),nn.SiLU())
class Net(nn.Module):
    def __init__(s,c=32):
        super().__init__();s.a=nn.Sequential(nn.Conv2d(43,64,1),nn.SiLU(),cb(64,c));s.d1=nn.Sequential(cb(c,c*2,2),cb(c*2,c*2));s.d2=nn.Sequential(cb(c*2,c*3,2),cb(c*3,c*3));s.d3=nn.Sequential(cb(c*3,c*4,2),cb(c*4,c*4),cb(c*4,c*4))
        s.u2=cb(c*7,c*3);s.u1=cb(c*5,c*2);s.u0=nn.Sequential(cb(c*3,c),cb(c,c));s.h=nn.Conv2d(c,1,1);s.sp=nn.Sequential(nn.Conv2d(c+64,96,1),nn.SiLU(),nn.Conv2d(96,31,1));s.pre=nn.Sequential(nn.Conv2d(36,64,3,1,1),nn.SiLU(),nn.Conv2d(64,64,1),nn.SiLU())
        nn.init.zeros_(s.h.weight);nn.init.zeros_(s.h.bias);nn.init.zeros_(s.sp[-1].weight);nn.init.zeros_(s.sp[-1].bias);s.register_buffer("inv",torch.tensor(INV))
    def forward(s,x):
        up=lambda t:Fn.interpolate(t,scale_factor=2,mode="bilinear",align_corners=False)
        a=s.a(x);b=s.d1(a);c=s.d2(b);d=s.d3(c);c=s.u2(torch.cat([up(d),c],1));b=s.u1(torch.cat([up(c),b],1));f=s.u0(torch.cat([up(b),a],1))
        y=x[:,7:];y1=Fn.avg_pool2d(y,3,1,1);base=torch.einsum("lv,bvhw->blhw",s.inv,y1)
        return x[:,0]+s.h(f)[:,0],Fn.softplus((base+s.sp(torch.cat([f,s.pre(y)],1)))*8)/8
def dep(p,t,F):
    n=F.sum((1,2)).clamp(min=1);e=(p-t)*F;m=e.sum((1,2))/n;e=(p-t-m[:,None,None])*F;return (Fn.smooth_l1_loss(e,torch.zeros_like(e),beta=.3,reduction="none").sum((1,2))/n).mean()
def ang(p,t,F,v):
    p,t=p[:,v],t[:,v];c=(p*t).sum(1)/(p.norm(dim=1)*t.norm(dim=1)+1e-6);return ((1-c.clamp(max=1)+1e-7).sqrt()*F).sum()/F.sum()
