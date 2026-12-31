from evalnet import run
import numpy as np,json,scipy.ndimage as ndi
import mg_val as V
from mg_solve import NAMES,OBJ,O_
from concurrent.futures import ProcessPoolExecutor
cal=json.load(open(O_+"cal.json"))["px"]
def one(n):
    d=int(n.split("_")[0]);L=[q for q in NAMES if q.startswith(f"{d}_")];z=np.load(O_+f"p_{n}.npz");F=z["F"];C,c=V.z[f"C_all{d}"],V.z[f"c_all{d}"][L.index(n)]
    r=z["D"]-np.einsum("vk,vkn->vn",np.c_[C,c],z["N"]);ty,tx,W=z["ty"],z["tx"],z["W"]
    ne=np.zeros((5,)+F.shape,"f4");ne[:,F]=np.stack([(ty*r).sum(0),(tx*r).sum(0),(ty*ty).sum(0),(tx*tx).sum(0),(ty*tx).sum(0)])*W
    m,h,s=run(z["y"].astype("f4"),ne,F,cal[str(d)]);return n,F,m,h,s.astype("f2")
def job(o):
    ref=f"8_{o}_up";r={}
    for d,s in((8,1),(10,1.139),(13,1.316)):
        for q in("up","side"):
            n=f"{d}_{o}_{q}"
            if n==ref or n in V.BAD: continue
            b=max((V.al(ref,n,s,t) for t in ((0,) if q=="up" else (-np.pi/2,np.pi/2))),key=lambda q:q[0])
            for k in("map","net"):
                a=V.get(ref,k)[2]/cal["8"];w=V.warp(n,b[3],k)/cal[str(d)];ok=np.isfinite(a)&np.isfinite(w);u,v=a[ok]-np.median(a[ok]),w[ok]-np.median(w[ok]);r[n,k]=(np.corrcoef(u,v)[0,1],np.std(u-v)/2**.5,u.std())
    return o,r
if __name__=="__main__":
    S={}
    for n in NAMES:
        n,F,m,h,s=one(n);V.z["map|"+n]=m[F]*cal[n.split("_")[0]];V.z["net|"+n]=h[F]*cal[n.split("_")[0]];S[n+"_F"]=F;S[n+"_m"]=m.astype("f4");S[n+"_h"]=h.astype("f4");S[n+"_s"]=s
    np.savez("real.npz",**S)
    with ProcessPoolExecutor(4) as ex: R=dict(ex.map(job,OBJ))
    for k in("map","net"):
        for kk in("8_side","10_up","10_side","13_up","13_side"):
            v=np.array([r[n,kq] for o,r in R.items() for n,kq in r if kq==k and n.split("_")[0]+"_"+n.split("_")[2]==kk]);print(k,kk,"corr %.2f sd %.2f mm relief sd %.2f mm | rel %.2f"%(*np.median(v,0),np.median(v[:,1]/v[:,2])))
