from mg_spec import *
E0=np.mean([g[n][:72].reshape(36,2)-G@g[n][72:].reshape(3,2) for n in NAMES],0)   # fixed lens offsets
K,HP=6,8
S_=np.load("/root/cap/out/spec.npz");t=(wl-400)/600
B=S_["A"]@np.array([np.cos(np.pi*j*t) for j in range(K)]).T
b0=(stack("13_empty",3)/yw[13][:,None,None])[:,100:121,100:121].mean((1,2)) 
OFF=-G[:,1:]
yy,xx=np.mgrid[-RR:RR+1,-RR:RR+1]/100.
def shift(n):   # the ducks are taller than the crop centred on their body
    d,o,r=n.split("_");k={8:1,10:.88,13:.76}[int(d)]*(28 if o=="duckbow" else 14 if o=="duckhat" else 0)
    return np.array([k,0]) if r=="up" else np.array([0,-k])
def st2(n,sg=.8):
    f=ndi.spline_filter(ndi.gaussian_filter(load(n),sg),3).astype("f4");p=G@g[n][72:].reshape(3,2)+E0+shift(n)
    d=int(n.split("_")[0]);return (np.maximum(crop(f,p,RR),0)[:,::-1,::-1]/yw[d][:,None,None]).astype("f4")
def mask(n,y):
    y=ndi.gaussian_filter(y,(0,1.2,1.2));m=y.mean(0);b=b0.mean();o=n.split("_")[1];d=int(n.split("_")[0])
    a=np.degrees(np.arccos(np.clip(np.tensordot(b0/np.linalg.norm(b0),y/np.maximum(np.linalg.norm(y,axis=0),1e-6),1),-1,1)))
    r=100*np.hypot(yy,xx);F=(m>1.75*b)&(r<(109 if 'duck' in n else 104))
    if o in("tree","tulip","basket"): F|=(a>5)&(m>dict(tree=.72,tulip=.42,basket=.8)[o]*b)&(r<{8:82,10:72,13:60}[d])
    F=ndi.binary_opening(F,iterations=2);F=ndi.binary_closing(F,iterations=4)
    l,k=ndi.label(ndi.binary_dilation(F,iterations=3));s=ndi.sum(F,l,range(1,k+1));c=1+int(np.argmax([(q*np.exp(-(r[l==i+1].mean()/50)**2)) for i,q in enumerate(s)]))
    return ndi.binary_fill_holes(F&(l==c)),m
def prep(n,save=True):
    y=st2(n);F,m=mask(n,y);U=np.linalg.qr(B)[0];pr=lambda X:np.tensordot((U@U.T).astype("f4"),X,1)
    hi=lambda X:X-ndi.gaussian_filter(X,(0,HP,HP));M=pr(y);gy,gx=np.gradient(M,axis=1),np.gradient(M,axis=2)
    rest=lambda X:hi(X-pr(X))
    q=dict(D=rest(y),ty=rest(-OFF[:,0][:,None,None]*gy),tx=rest(-OFF[:,1][:,None,None]*gx))
    N=np.stack([hi(-(xx*gx+yy*gy)),hi(yy*gx-xx*gy),hi(-gx),hi(-gy),hi(M)],1)
    out={k:v[:,F].astype("f4") for k,v in q.items()};out["N"]=N[:,:,F].astype("f4");out["W"]=(1/np.maximum(m,.05))[F].astype("f4")
    np.savez(f"/root/cap/out/p_{n}.npz",F=F,m=m.astype("f4"),y=y.astype("f2"),**out);return F,m
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: r=list(ex.map(prep,[n for n in NAMES if 'duck' in n]))
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    fig,ax=plt.subplots(6,14,figsize=(28,12.5))
    for k,(n,(F,m)) in enumerate(zip([n for n in NAMES if 'duck' in n],r)):
        a=ax[k//28*2+k%2,(k%28)//2];a.imshow(np.clip(m,0,.9)**.6,cmap="gray");a.contour(F,[.5],colors="r",linewidths=1.2);a.axis("off");a.set_title(f"{n} {F.sum()}",fontsize=9)
    plt.tight_layout();plt.savefig("/root/w/mg_mask.png",dpi=60)
