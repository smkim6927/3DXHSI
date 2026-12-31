import os;os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from concurrent.futures import ProcessPoolExecutor
O_="/root/cap/out/"
OBJ="sun tree star rainbow tulip ysun flower duckhat duckbow ballon lolipop basket sunflower paw".split()
NAMES=[f"{d}_{o}_{s}" for d in(8,10,13) for o in OBJ for s in("up","side")]
c=np.arange(6)-2.5;GR=np.stack(np.meshgrid(c,c,indexing="ij"),-1).reshape(36,2)
def lap(F):
    i=-np.ones(F.shape,int);i[F]=np.arange(F.sum());L=0
    for a,b in((i[:-1],i[1:]),(i[:,:-1],i[:,1:])):
        q=(a>=0)&(b>=0);n=q.sum();E=sp.csr_matrix((np.r_[np.ones(n),-np.ones(n)],(np.r_[:n,:n],np.r_[a[q],b[q]])),shape=(n,F.sum()));L=L+E.T@E
    return L
class Sc:
    def __init__(s,n,sel,mode,perm,lam):
        z=np.load(O_+f"p_{n}.npz");s.F=z["F"];s.D=z["D"][sel];s.N=z["N"][sel];s.W=z["W"]
        ty,tx=z["ty"],z["tx"]
        if perm is not None:
            pass
        s.t=(ty[sel] if mode!="col" else 0)+(tx[sel] if mode!="row" else 0)
        den=s.W*(s.t**2).sum(0);s.s=np.median(den);s.lu=spl.splu((sp.diags(den/s.s)+lam*lap(s.F)+1e-6*sp.eye(len(den))).tocsc())
        s.NN=np.einsum("vkn,vln,n->vkl",s.N,s.N,s.W,optimize=True)
    def map(s,C,c):
        r=s.D-np.einsum("vk,vkn->vn",np.c_[C,c],s.N);s.d=s.lu.solve((s.W*(s.t*r).sum(0)/s.s).astype(float));return s.d
    def rhs(s): return np.einsum("vkn,vn,n->vk",s.N,s.D-s.t*s.d,s.W,optimize=True)
def solve(names,sel=np.arange(36),mode="both",lam=30.,iters=10,prior=1e-2):
    """common per lens: scale, rotation. per scene: shift(2), gain. shifts have a weak pull to 0 (lens positions are calibrated)"""
    S=[Sc(n,sel,mode,None,lam) for n in names];J=len(sel);C=np.zeros((J,2));c=np.zeros((len(S),J,3))
    for _ in range(iters):
        for a,s in enumerate(S): s.map(C,c[a])
        R=[s.rhs() for s in S]
        for v in range(J):
            H=np.zeros((2,2));h=np.zeros(2);inv=[]
            for s,r in zip(S,R):
                M=s.NN[v];Q=np.linalg.inv(M[2:,2:]);inv.append(Q);H+=M[:2,:2]-M[:2,2:]@Q@M[2:,:2];h+=r[v,:2]-M[:2,2:]@Q@r[v,2:]
            C[v]=np.linalg.solve(H,h)
            for a,(s,r) in enumerate(zip(S,R)): c[a,v]=inv[a]@(r[v,2:]-s.NN[v][2:,:2]@C[v])
    return {n:s.d for n,s in zip(names,S)},C,c
if __name__=="__main__":
    import time;t=time.time();ev=np.arange(0,36,2);ev=np.array([i for i in range(36) if (i//6+i%6)%2==0]);od=np.setdiff1d(np.arange(36),ev)
    jobs={}
    for d in(8,10,13):
        L=[n for n in NAMES if n.startswith(f"{d}_")];jobs[f"all{d}"]=(L,)
        jobs[f"ev{d}"]=(L,ev);jobs[f"od{d}"]=(L,od)
        jobs[f"row{d}"]=(L,np.arange(36),"row");jobs[f"col{d}"]=(L,np.arange(36),"col")
    with ProcessPoolExecutor(4) as ex: f={k:ex.submit(solve,*a) for k,a in jobs.items()};r={k:v.result() for k,v in f.items()}
    out={}
    for k,(m,C,c) in r.items():
        out["C_"+k]=C;out["c_"+k]=c
        for n,d in m.items(): out[k.rstrip("0123456789")+"|"+n]=d
    np.savez(O_+"depth.npz",**out);print(time.time()-t)
    for n in NAMES:
        a,e,o,rw,cl=(out[f"{k}|{n}"] for k in("all","ev","od","row","col"))
        print(f"{n:18s} p5-95 {np.ptp(np.percentile(a,[5,95])):.3f} mean {a.mean():+.4f} noise {(e-o).std()/2:.4f} eo {np.corrcoef(e,o)[0,1]:.2f} rc {np.corrcoef(rw,cl)[0,1]:.2f}")
    for d in(8,10,13): print(d,"scale coefs grid slope",np.linalg.lstsq(np.c_[np.ones(36),GR],r[f"all{d}"][1],rcond=None)[0].round(4).tolist())
