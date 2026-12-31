from syn import *
import scipy.sparse as sp,scipy.sparse.linalg as spl
from mg_solve import lap
from real_capture import smooth_inverse
def mapd(ne,F,lam):
    ny,nx,a,b,c=ne[:,F].astype(float);den=a+b+2*c;s=np.median(den);return den,s,spl.spsolve((sp.diags(den/s)+lam*lap(F)+1e-6*sp.eye(len(den))).tocsc(),(ny+nx)/s)
def dj(a):
    f,i,lam=a;ne,F,pm=f;return mapd(ne,F,lam)[2]/pm
def derr(p,t,w=None): p=p-np.median(p);t=t-np.median(t);return np.sqrt(((p-t)**2).mean()),np.polyfit(t,p,1)[0],np.corrcoef(p,t)[0,1]
def sam(p,t): return np.degrees(np.arccos(np.clip((p*t).sum(0)/np.maximum(np.linalg.norm(p,axis=0)*np.linalg.norm(t,axis=0),1e-9),-1,1)))
v2=vis[::2]
if __name__=="__main__":
    import sys;from concurrent.futures import ProcessPoolExecutor
    D={k:dict(np.load(k+".npz")) for k in("va","te")}
    with ProcessPoolExecutor(4) as ex:
        best=None
        for lam in(3,10,30,100,300,1000):
            d=D["va"];r=list(ex.map(dj,[((d["ne"][i],d["F"][i],d["pm"][i]),i,lam) for i in range(60)]));e=np.array([derr(r[i],d["h"][i][d["F"][i]]) for i in range(60)]);print("depth lam",lam,np.median(e,0).round(3))
            if best is None or np.median(e[:,0])<best[0]: best=(np.median(e[:,0]),lam)
        bs=None
        for lam in(.3,1,3,10,30):
            for g in(0,1,2):
                inv=smooth_inverse(A,lam);d=D["va"];e=[]
                for i in range(60):
                    F=d["F"][i]&(yy%2==0)&(xx%2==0);y=d["y"][i].astype("f4");y=gs(y,g) if g else y;p=np.maximum(inv@y[:,F],0)[::2][v2];e.append(np.median(sam(p,d["tru"][i][:,F].astype(float)[v2])))
                m=np.median(e)
                if bs is None or m<bs[0]: bs=(m,lam,g)
        print("best depth lam",best,"best spectrum",bs)
    np.savez("best.npz",dl=best[1],sl=bs[1],sg=bs[2])
