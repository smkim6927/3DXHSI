from mg_spec import *
from real_capture import loo_error
S=np.load("/root/cap/out/spec.npz");A=S["A"];vis=(wl>=500)&(wl<=750);O="sun tree star rainbow tulip ysun flower duckhat duckbow ballon lolipop basket sunflower paw".split()
z={n:np.load(f"/root/cap/out/p_{n}.npz") for n in NAMES}
Y={n:np.median(q["y"].astype(float)[:,q["F"]],1) for n,q in z.items()}
def loo(y,lam):
    e=[]
    for i in range(36):
        k=np.arange(36)!=i;e.append(A[i]@smooth_fit(y[k],A[k],lam)/y[i]-1)
    return 100*np.sqrt(np.mean(np.square(e)))
for lam in(.3,1,3,10,30): print("lam",lam,"LOO med %.2f%%"%np.median([loo(Y[f"{d}_{o}_up"],lam) for d in(8,10,13) for o in O[::2]]))
sam=lambda a,b:np.degrees(np.arccos(a@b/np.linalg.norm(a)/np.linalg.norm(b)))
for lam in(1,3,10):
    sp={n:smooth_fit(y,A,lam)[vis] for n,y in Y.items()}
    same=[sam(sp[f"8_{o}_up"],sp[f"{d}_{o}_{r}"]) for o in O for d in(8,10,13) for r in("up","side") if (d,r)!=(8,"up")]
    diff=[sam(sp[f"8_{a}_up"],sp[f"8_{b}_up"]) for i,a in enumerate(O) for b in O[:i]]
    print("lam",lam,"SAM same object med %.1f p90 %.1f | different objects med %.1f"%(np.median(same),np.percentile(same,90),np.median(diff)))
