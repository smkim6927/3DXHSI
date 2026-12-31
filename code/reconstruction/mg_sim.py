"""synthetic check: same shapes, colours and masks, known depth -> recovered relief gain and edge bias"""
import sys
import mg_prep as mp
from mg_prep import *
from mg_solve import solve,OBJ
import json
cal=json.load(open("/root/cap/out/cal.json"));px=cal["px"]["8"]
L=[f"8_{o}_{r}" for o in("sun","star","ysun","duckhat","duckbow","ballon","lolipop","paw") for r in("up","side")]
rng=np.random.default_rng(0)
def truth(F):   # dome 4 mm high, falling to 0 at the outline
    D=ndi.distance_transform_edt(F);t=np.clip(D/D.max(),0,1);return 4*np.sqrt(1-(1-t)**2)*F
def sim(a):
    n,kind=a;z=np.load(f"/root/cap/out/p_{n}.npz");y=z["y"].astype("f4");F=z["F"];U=np.linalg.qr(B)[0]
    I=np.tensordot(U@U.T,ndi.gaussian_filter(y,(0,.6,.6)),1)          # spectral model image, sharp reference
    h=truth(F)*px if kind!="flat" else np.zeros(F.shape)
    if kind=="step": h=np.where(F,h,-3*px)                                  # paper 3 mm behind the outline
    ii,jj=np.mgrid[:221,:221].astype(float);o=np.zeros_like(y)
    for v in range(36): o[v]=ndi.map_coordinates(I[v],[ii-OFF[v,0]*h,jj-OFF[v,1]*h],order=3,mode="nearest")
    o+=rng.normal(size=o.shape)*np.sqrt(np.maximum(o,.002))*.012
    return n,kind,F,o.astype("f4"),h/px
def prep2(a):
    n,k,F,y,h=sim(a);m0=(mp.mask,mp.st2,np.savez);mp.st2=lambda n_,sg=.8:y;mp.mask=lambda n_,y_:(F,ndi.gaussian_filter(y_,(0,1.2,1.2)).mean(0))
    mp.O=None;real=np.savez
    np.savez=lambda f,**q:real(f.replace("/p_",f"/p_{k}-"),**q)
    try: mp.prep(n)
    finally: np.savez=real;mp.mask,mp.st2=m0[:2]
    return k,n,F,h
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(prep2,[(n,k) for k in("flat","dome","step") for n in L],chunksize=2))
    with ProcessPoolExecutor(3) as ex: S={k:ex.submit(solve,[f"{k}-{n}" for n in L]) for k in("flat","dome","step")};S={k:v.result()[0] for k,v in S.items()}
    for k in("flat","dome","step"):
        o=[]
        for kk,n,F,h in R:
            if kk!=k: continue
            d=S[k][f"{k}-{n}"]/px;t=h[F];D=ndi.distance_transform_edt(F)[F];q=D>8
            g=np.polyfit(t,d,1)[0] if k!="flat" else np.nan;gi=np.polyfit(t[q],d[q],1)[0] if k!="flat" else np.nan;e=(d-d[q].mean())-(t-t[q].mean())
            o.append((g,gi,e[D<5].mean(),e[q].std()))
        print(k,"gain all %.2f | gain inside %.2f | edge bias %.2f mm | inside err sd %.2f mm"%tuple(np.median(o,0)),np.round([x[0] for x in o],2).tolist())
