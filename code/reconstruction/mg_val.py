import os;os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np,json,scipy.ndimage as ndi,scipy.optimize as so
from concurrent.futures import ProcessPoolExecutor
from mg_solve import NAMES,OBJ
O_="/root/cap/out/";g=dict(np.load(O_+"grid.npz"));z=dict(np.load(O_+"depth.npz"));H=110
yy,xx=np.mgrid[-H:H+1,-H:H+1].astype(float)
BAD=("13_sun_up","13_sun_side")
def pit(n): f=g[n][72:].reshape(3,2);return (np.hypot(*f[1])+np.hypot(*f[2]))/2
def get(n,key="all"):
    q=np.load(O_+f"p_{n}.npz");F=q["F"];m=np.full(F.shape,np.nan);m[F]=z[key+"|"+n];return q["m"].astype(float),F,m
def al(a,b,s0,t0):
    A,FA,_=get(a);B,FB,_=get(b);hp=lambda x:x-ndi.gaussian_filter(x,12)
    ca,cb=[np.array(ndi.center_of_mass(F)) for F in(FA,FB)];W=ndi.gaussian_filter(ndi.binary_dilation(FA,iterations=3)*1.,2);h=hp(A)
    def co(v):
        s,t=np.exp(v[0]),v[1];Y,X=yy+H-ca[0],xx+H-ca[1];return np.array([(Y*np.cos(t)-X*np.sin(t))/s+cb[0]+v[2],(Y*np.sin(t)+X*np.cos(t))/s+cb[1]+v[3]])
    def cost(v): q=hp(ndi.map_coordinates(B,co(v),order=1,mode="nearest"));return 1-(q*h*W).sum()/np.sqrt((q*q*W).sum()*(h*h*W).sum())
    best=None
    for dt in(-.12,0,.12):
        x0=np.array([np.log(s0),t0+dt,0,0]);sx=np.vstack([x0,x0+[.05,0,0,0],x0+[0,.08,0,0],x0+[0,0,4,0],x0+[0,0,0,4]])
        r=so.minimize(cost,x0,method="Nelder-Mead",options=dict(initial_simplex=sx,xatol=1e-3,fatol=1e-6,maxiter=260))
        if best is None or r.fun<best.fun: best=r
    return 1-best.fun,np.exp(best.x[0]),np.degrees(best.x[1]),co(best.x)
def warp(b,co,key="all"):
    _,F,m=get(b,key);w=ndi.map_coordinates(F*1.,co,order=1);v=ndi.map_coordinates(np.where(F,m,0),co,order=1);return np.where(w>.9,v/np.maximum(w,.1),np.nan)
def job(o):
    ref=f"8_{o}_up";out={}
    for d,s in((8,1),(10,1.139),(13,1.316)):
        for r in("up","side"):
            n=f"{d}_{o}_{r}"
            if n==ref: continue
            best=max((al(ref,n,s,t) for t in ((0,) if r=="up" else (-np.pi/2,np.pi/2))),key=lambda q:q[0]);out[n]=(best[:3],warp(n,best[3]))
    return o,get(ref)[2],out
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(job,OBJ))
    s10=[];s13=[]
    for o,_,q in R:
        for r in("up","side"):
            a=q.get(f"8_{o}_{r}",((1,1,0),))[0][1]
            s10.append(q[f"10_{o}_{r}"][0][1]/a);
            if o!="sun": s13.append(q[f"13_{o}_{r}"][0][1]/a)
    r10,r13=np.median(s10),np.median(s13);print("size ratio 8/10 %.4f sd %.4f | 8/13 %.4f sd %.4f"%(r10,np.std(s10),r13,np.std(s13)))
    p={d:np.array([pit(n) for n in NAMES if n.startswith(f"{d}_") and n not in BAD]) for d in(8,10,13)};pm={d:v.mean() for d,v in p.items()};print({d:(round(v.mean(),3),round(v.std(),3)) for d,v in p.items()})
    k=(pm[8]-pm[13])/(1-1/r13);P=pm[8]-k;Z8=50/(r13-1);f=k*Z8/P
    print("held-out 10 cm: P %.2f px (%.4f mm) f %.3f mm Z8 %.1f"%(P,P*.0024,f,Z8))
    for d in(8,10,13): Z=k*Z8/(p[d]-P);print(d,"Z mean %.1f sd %.2f  -> relative to 8cm set: %.1f"%(Z.mean(),Z.std(),Z.mean()-Z8))
    q=np.array([0,20,50.]);r=np.array([1,r10,r13]);Z8b=((r-1)*q).sum()/((r-1)**2).sum()
    A=np.c_[np.ones(3),1/r];(P2,k2),*_=np.linalg.lstsq(A,np.array([pm[8],pm[10],pm[13]]),rcond=None);f2=k2*Z8b/P2
    print("all: P %.2f px (%.4f mm) k %.3f Z8 %.1f f %.3f ; ring->lens %.1f mm; mm/px at 8: %.4f"%(P2,P2*.0024,k2,Z8b,f2,Z8b-80,Z8b*.0024/f2))
    Zd={8:Z8b,10:Z8b*r10,13:Z8b*r13};px={d:P2*f2/Zd[d]**2 for d in Zd};print("px per mm",px)
    cs={};fused={}
    for o,ref,q in R:
        a=ref/px[8];L=[a]
        for n,((c,s,t),w) in q.items():
            b=w/px[int(n.split("_")[0])];ok=np.isfinite(a)&np.isfinite(b);u,v=a[ok]-np.median(a[ok]),b[ok]-np.median(b[ok]);kk=n.split("_")[0]+n.split("_")[2]
            cs.setdefault(kk,[]).append((np.corrcoef(u,v)[0,1],np.std(u-v)/np.sqrt(2),v.std()/u.std(),c,abs(t)))
            if n not in BAD and c>.6: L.append(b)
        X=np.array(L);X=X-np.nanmedian(X.reshape(len(X),-1),1)[:,None,None];cnt=np.isfinite(X).sum(0);fu=np.where((cnt>=3)&np.isfinite(a),np.nanmedian(X,0),np.nan);fused[o]=fu;fused[o+"_n"]=len(L)
    for kk,v in cs.items(): v=np.array(v);print(kk,"vs 8up: depth corr med %.2f  sd(mm) med %.2f  relief ratio med %.2f  image match min %.2f"%(*np.median(v[:,:3],0),v[:,3].min()),v[:,0].round(2).tolist())
    np.savez_compressed(O_+"fused.npz",**fused);json.dump(dict(P=P2,f=f2,Z=Zd,px=px,r10=r10,r13=r13),open(O_+"cal.json","w"))
