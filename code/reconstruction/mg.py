"""grid registration for the 2026-12-30 magnet captures"""
import os;os.environ.setdefault("OMP_NUM_THREADS","1")
import sys;sys.path.insert(0,"/mnt/project-files/mta-setup/code")   # needs real_capture.py, measured_phi.py
import numpy as np, scipy.ndimage as ndi, glob
from PIL import Image
D="/root/cap/raw/";R=100
c=np.arange(6)-2.5
G=np.c_[np.ones(36),np.stack(np.meshgrid(c,c,indexing="ij"),-1).reshape(36,2)]
dark=np.array(Image.open(D+"dark.bmp").convert("L")).astype(np.float32);DK=float(np.median(dark))
def load(n): return np.array(Image.open(D+n+".bmp").convert("L")).astype(np.float32)-DK
def crop(img,p,R=R):
    ii,jj=np.mgrid[-R:R+1,-R:R+1]
    return np.array([ndi.map_coordinates(img,[ii+a,jj+b],order=3,mode="nearest",prefilter=False) for a,b in p])
def init(img):
    b=ndi.uniform_filter(np.minimum(img,np.percentile(img,99.7)),61)[::4,::4]
    best=None
    for pt in (294.5,296.5,298.5):
        for th in(-.012,-.006,0,.006,.012):
            off=G[:,1:]@(pt*np.array([[1,-th],[th,1]]))   # rows (di,dj)
            for i0 in range(830,1240,8):
                ii=np.round((off[:,0]+i0)/4).astype(int)
                if ii.min()<0 or ii.max()>=b.shape[0]: continue
                j=np.arange(1200,1900,8)
                jj=np.round((off[:,1][:,None]+j)/4).astype(int)
                s=np.sqrt(np.maximum(b[ii[:,None],jj],0)).sum(0);k=s.argmax()
                if best is None or s[k]>best[0]: best=(s[k],off+[i0,j[k]])
    return best[1]
def refine(img,p,mask_fn=None,it=25,hp=12):
    """Gauss-Newton shift+gain registration to the running mean template (high-passed)"""
    f=ndi.spline_filter(ndi.gaussian_filter(img,1.0),3).astype(np.float32)
    for k in range(it):
        S=crop(f,p);g=np.median(S[:,60:141,60:141].mean((1,2)));S=S/np.maximum(S[:,60:141,60:141].mean((1,2)),1e-6)[:,None,None]
        H=S-ndi.gaussian_filter(S,(0,hp,hp));T=np.median(H,0)
        gy,gx=np.gradient(T);W=win
        A=np.stack([gy,gx,T],-1)*W[...,None];A=A.reshape(-1,3)
        P=np.linalg.pinv(A)
        d=np.array([P@((h-T)*W).ravel() for h in H])[:,:2]
        d=np.clip(d,-6,6);p=p-d*(1 if k>2 else .8)
        if np.abs(d-0).max()<.002: break
    fit=np.linalg.lstsq(G,p,rcond=None)[0]
    return p,fit,p-G@fit,np.abs(d).max(),S,T
yy,xx=np.mgrid[-R:R+1,-R:R+1];win=np.clip((92-np.hypot(yy,xx))/15,0,1)
def pitch(fit): return np.hypot(*fit[1]),np.hypot(*fit[2])
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    N=[os.path.basename(f)[:-4] for f in sorted(glob.glob(D+"*"))];N.remove("dark")
    with ProcessPoolExecutor() as ex: r=list(ex.map(run:=__import__("mg").one,N))
    np.savez("/root/cap/out/grid.npz",**{n:np.r_[a[0].ravel(),a[1].ravel()] for n,a in zip(N,r)})
    for n,a in zip(N,r):
        print(f"{n:18s} pitch {pitch(a[1])[0]:.3f} {pitch(a[1])[1]:.3f} c {a[1][0].round(1)} tilt {a[1][1,1]/a[1][1,0]:.4f} res {np.sqrt((a[2]**2).mean()):.3f} last {a[3]:.3f}")
def one(n):
    img=load(n);return refine(img,init(img))[:4]
