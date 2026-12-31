import mg_prep as mp
from mg_prep import *
def mask2(n,y):
    y=ndi.gaussian_filter(y,(0,2,2));m=y.mean(0);b=b0.mean();o=n.split("_")[1];d=int(n.split("_")[0])
    a=np.degrees(np.arccos(np.clip(np.tensordot(b0/np.linalg.norm(b0),y/np.maximum(np.linalg.norm(y,axis=0),1e-6),1),-1,1)))
    r=100*np.hypot(yy,xx);k={8:1,10:.88,13:.76}[d];ring=(r>70*k)&(r<80*k)
    loc=np.median(m[ring]);th=np.median(a[r<80*k][(m[r<80*k]>.8*loc)&(m[r<80*k]<1.15*loc)])+1.0
    F=(m>1.5*loc)|((a>th)&(m>dict(tree=.6,tulip=.38)[o]*loc));F&=r<72*k
    F=ndi.binary_opening(F,iterations=2);F=ndi.binary_closing(F,iterations=5);l,q=ndi.label(F);s=ndi.sum(F,l,range(1,q+1));F=l==1+s.argmax()
    return ndi.binary_fill_holes(F),m
mp.mask=mask2
L=[n for n in NAMES if "tree" in n or "tulip" in n]
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: r=list(ex.map(mp.prep,L))
    import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,6,figsize=(20,7))
    for a,n,(F,m) in zip(ax.ravel(),L,r): a.imshow(np.clip(m,0,.35),cmap="gray");a.contour(F,[.5],colors="r");a.set_title(n);a.axis("off")
    plt.tight_layout();plt.savefig("/root/w/fm.png",dpi=50)
