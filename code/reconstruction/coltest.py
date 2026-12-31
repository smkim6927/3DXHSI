from mg_spec import *
from skimage import color
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
S=np.load("/root/cap/out/spec.npz");A=S["A"]
def gapv(n,q=.0):   # stray light per lens: darkest ring midway between lenses
    a=load(n);p=g[n][:72].reshape(36,2);t=[]
    for i,j in p:
        v=[]
        for di,dj in((147,147),(147,-147),(-147,147),(-147,-147)):
            y,x=int(i+di),int(j+dj)
            if 8<y<2040 and 8<x<3064: v.append(a[y-6:y+7,x-6:x+7].mean())
        t.append(min(v))
    return np.array(t)
gw=gapv("8_white")
cx=lambda w,m,s:np.exp(-.5*((w-m)/s)**2)
X=1.06*cx(wl,599.,38)+.36*cx(wl,446,19);Y=cx(wl,557,46);Z=1.78*cx(wl,449,23)   # CIE 1931 approximation
def rgb(n,lam,stray,mode):
    y=stack(n,1.0)
    w=yw[8]
    if stray: y=np.maximum(y-gapv(n)[:,None,None],0);w=w-gw
    c=np.maximum(smooth_inverse(A,lam)@(y/w[:,None,None]).reshape(36,-1),0)
    if mode=="band":
        r=np.stack([c[(wl>=a)&(wl<=b)].mean(0) for a,b in((620,680),(550,590),(500,520))],-1);r=np.clip(r/np.percentile(r,99.3),0,1)**(1/1.8)
    else:
        T=np.stack([(M[:,None]*c).sum(0)/M.sum()*k for M,k in((X,.9505),(Y,1),(Z,1.089))],-1);T/=np.percentile(T[:,1],99.3);r=color.xyz2rgb(np.clip(T,0,1.2)[None])[0]
    return np.clip(r,0,1).reshape(221,221,3)
if __name__=="__main__":
    N=["8_sun_up","8_tree_up","8_star_up","8_tulip_up","8_ysun_up","8_ballon_up","8_basket_up","8_sunflower_up"];C=[(10,0,"band"),(10,0,"cie"),(2,0,"cie"),(.5,0,"cie"),(2,1,"cie"),(.5,1,"cie")]
    with ProcessPoolExecutor(4) as ex: f=[[ex.submit(rgb,n,*c) for n in N] for c in C]
    fig,ax=plt.subplots(6,8,figsize=(20,15.5))
    for i,c in enumerate(C):
        for j,n in enumerate(N): ax[i,j].imshow(f[i][j].result());ax[i,j].axis("off");ax[i,j].set_title(f"{n[2:]} {c}",fontsize=9)
    plt.tight_layout();plt.savefig("coltest.png",dpi=60);print((gw/yw[8]).round(3).tolist(),(gapv("8_sun_up")/yw[8]).mean())
