from kpv import *
from concurrent.futures import ProcessPoolExecutor
import json
def syn_(i):
    q=np.load("te_small.npz");F=q["F"][i];D,C,e,k=fit(q["y"][i],F,q["pm"][i],T=240,b0=1.);m=mapd(q["ne"][i],F,30.)[2]/q["pm"][i];t=q["h"][i][F];return i,D,C,e,k,derr(D[F],t),derr(m,t)
def real_(n):
    from mg_solve import NAMES,O_
    z=np.load(O_+f"p_{n}.npz");d=int(n.split("_")[0]);L=[q for q in NAMES if q.startswith(f"{d}_")];w=np.load(O_+"depth.npz");C,c=w[f"C_all{d}"],w[f"c_all{d}"][L.index(n)];y=z["y"].astype("f4");F=z["F"];pm=json.load(open(O_+"cal.json"))["px"][str(d)]
    Y,X=np.mgrid[:221,:221].astype(float);yn,xn=(Y-110)/100,(X-110)/100
    o=np.stack([ndi.map_coordinates(y[v],[Y+C[v,0]*yn+C[v,1]*xn+c[v,1],X+C[v,0]*xn-C[v,1]*yn+c[v,0]],order=3,mode="nearest")/(1+c[v,2]) for v in range(36)])
    i,j=np.where(F);cy,cx=(i.min()+i.max())//2,(j.min()+j.max())//2;a,b=np.clip(cy-76,0,221-152),np.clip(cx-76,0,221-152);s=np.s_[a:a+152,b:b+152]
    D,_,e,k=fit(o[:,s[0],s[1]],F[s],pm,T=240,b0=1.);R=np.zeros((221,221),"f4");R[s]=D;return n,R,e,k
if __name__=="__main__":
    ids=list(range(0,120,10));q=np.load("te.npz");np.savez("te_small.npz",**{k:q[k][ids] for k in("y","ne","F","pm","h","tru")})
    with ProcessPoolExecutor(4) as ex:
        A=[];
        for r in ex.map(syn_,range(12)): A.append(r);print(r[0],r[4],round(r[3],4),np.round(r[5],2),np.round(r[6],2),flush=True)
        np.savez("kfin_syn.npz",D=np.stack([a[1] for a in A]),C=np.stack([a[2] for a in A]));print("syn done",flush=True)
        o={}
        for n,R,e,k in ex.map(real_,[f"{d}_{o}_up" for o in("star","duckhat","duckbow","ysun") for d in(8,10)]): o[n]=R;print(n,k,round(e,4),flush=True)
        np.savez("kfin_real.npz",**o);print("real done",flush=True)
