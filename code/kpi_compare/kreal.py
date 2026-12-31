from kpv import *
from concurrent.futures import ProcessPoolExecutor
import json
def syn_(i):
    q=np.load("te_small.npz");F=q["F"][i];D,C,e,k=fit(q["y"][i],F,q["pm"][i],T=240,b0=1.);m=mapd(q["ne"][i],F,30.)[2]/q["pm"][i];t=q["h"][i][F];return i,D,C,e,k,derr(D[F],t),derr(m,t)
def real_(n):
    from mg_solve import NAMES,O_
    z=np.load(O_+f"p_{n}.npz");d=int(n.split("_")[0]);L=[q for q in NAMES if q.startswith(f"{d}_")];w=np.load(O_+"depth.npz");C,c=w[f"C_all{d}"],w[f"c_all{d}"][L.index(n)];y=z["y"].astype("f4");F=z["F"];pm=json.load(open(O_+"cal.json"))["px"][str(d)]
    Y,X=np.mgrid[:221,:221].astype(float);yn,xn=(Y-110)/100,(X-110)/100
    o=np.stack([ndi.map_coordinates(y[v],[Y+C[v,0]*yn+C[v,1]*xn+c[v,1],X+C[v,0]*xn-C[v,1]*yn+c[v,0]],order=3,mode="nearest") for v in range(36)])
    i,j=np.where(F);K=int(max(152,np.ptp(i)+15,np.ptp(j)+15));cy,cx=(i.min()+i.max())//2,(j.min()+j.max())//2;a,b=np.clip(cy-K//2,0,221-K),np.clip(cx-K//2,0,221-K);s=np.s_[a:a+K,b:b+K]
    D,_,e,k=fit(o[:,s[0],s[1]],F[s],pm,T=265,b0=1.);R=np.zeros((221,221),"f4");R[s]=D;return n,R,e,k
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex:
        o={}
        for n,R,e,k in ex.map(real_,[f"{d}_{o}_up" for o in("star","duckhat","duckbow","ysun") for d in(8,10)]): o[n]=R;print(n,k,round(e,4),flush=True)
        np.savez("kfin_real.npz",**o);print("real done",flush=True)
