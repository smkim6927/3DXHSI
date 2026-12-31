from mg import *
from concurrent.futures import ProcessPoolExecutor
from real_capture import smooth_fit,smooth_inverse,loo_error,MIRROR
from measured_phi import read_phi
wl,Phi=read_phi("/mnt/project-files/mta-setup/data/phi_400_1000.csv")
g=dict(np.load("/root/cap/out/grid.npz"));RR=110
NAMES=[f"{d}_{o}_{s}" for d in(8,10,13) for o in "sun tree star rainbow tulip ysun flower duckhat duckbow ballon lolipop basket sunflower paw".split() for s in("up","side")]
def stack(n,sg=.8):
    f=ndi.spline_filter(ndi.gaussian_filter(load(n),sg),3).astype("f4")
    return np.maximum(crop(f,g[n][:72].reshape(36,2),RR),0)[:,::-1,::-1]
W={d:stack(f"{d}_white",2) for d in(8,10,13)}
yw={d:w[:,95:126,95:126].mean((1,2)) for d,w in W.items()}
idx=np.arange(36).reshape(6,6)
P=Phi[MIRROR]
if __name__=="__main__":
    for d in yw: print(d,"white level",yw[d].mean().round(1),"ratio to 10cm sd %.2f%%"%(100*(yw[d]/yw[d].mean()/(yw[10]/yw[10].mean())).std()))
    for f in(0,1):
        for r in range(4): print("mirror" if f else "same",r*90,"white LOO %.1f%%"%loo_error(yw[10],Phi[np.rot90(idx[:,::-1] if f else idx,r).ravel()]))
    L=smooth_fit(yw[10]/yw[10].mean(),P,1.0);gain=yw[10]/yw[10].mean()/(P@L)
    print("gain",gain.reshape(6,6).round(3));print("light",dict(zip(wl[::5].astype(int),(L[::5]/L.max()).round(2))))
    A=P*L;A=A/A.sum(1,keepdims=True);inv=smooth_inverse(A,10.0)
    np.savez("/root/cap/out/spec.npz",A=A,L=L,inv=inv,wl=wl,yw=np.array([yw[d] for d in(8,10,13)]))
    vis=(wl>=500)&(wl<=750)
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    fig,ax=plt.subplots(6,14,figsize=(28,12.5))
    for k,n in enumerate(NAMES):
        d=int(n.split("_")[0]);y=(stack(n)/yw[d][:,None,None]).reshape(36,-1)
        c=(inv@y).T.reshape(221,221,-1)
        rgb=np.stack([c[...,(wl>=a)&(wl<=b)].mean(-1) for a,b in((610,680),(540,580),(430,500))],-1)
        a=ax[k//28*2+k%2,(k%28)//2];a.imshow(np.clip(rgb,0,1)**(1/2.2));a.set_title(n,fontsize=9);a.axis("off")
    plt.tight_layout();plt.savefig("/root/w/mg_rgb.png",dpi=60)
