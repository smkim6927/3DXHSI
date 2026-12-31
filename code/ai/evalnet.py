from net import *
from base import *
from concurrent.futures import ProcessPoolExecutor
import json,sys
net=Net();net.load_state_dict(torch.load("net.pt"));net.eval()
def run(y,ne,F,pm):
    H,W=F.shape;x,m=inp(y,ne,F,pm);h=(-H)%8;x=np.pad(x,((0,0),(0,h),(0,(-W)%8)))
    with torch.no_grad(): d,s=net(torch.tensor(x[None].astype("f4")))
    return m,d[0].numpy()[:H,:W],s[0].numpy()[:,:H,:W]
def syn(k="te"):
    d=dict(np.load(k+".npz"));o=[];q=[]
    b=np.load("best.npz");inv=smooth_inverse(A,float(b["sl"]))
    for i in range(len(d["F"])):
        F=d["F"][i];y=d["y"][i].astype("f4");m,h,s=run(y,d["ne"][i],F,d["pm"][i]);t=d["h"][i]
        T=d["tru"][i].astype(float)[v2][:,F];p0=np.maximum(inv@gs(y,float(b["sg"]))[:,F],0)[::2][v2]
        o.append([*derr(m[F],t[F]),*derr(h[F],t[F]),np.median(sam(p0,T)),np.median(sam(s[v2][:,F],T))]);q.append((y.mean(0),t,m,h,F))
    o=np.array(o);print(k,"median: classic rmse %.3f gain %.2f corr %.2f | net rmse %.3f gain %.2f corr %.2f | SAM classic %.2f net %.2f"%tuple(np.median(o,0)));print("  net better: depth %.0f%% colour %.0f%% of scenes"%(100*(o[:,3]<o[:,0]).mean(),100*(o[:,7]<o[:,6]).mean()));np.savez(f"syn_{k}.npz",o=o);return o,q
def ood(a):
    import mg_sim
    n,k=a;_,_,F,y,h=mg_sim.sim((n,k));f=feat(y,F);return n,k,F,y,h,f["ne"]
if __name__=="__main__":
    syn()
    import mg_sim
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(ood,[(n,k) for k in("flat","dome","step") for n in mg_sim.L[::2]]))
    for k in("flat","dome","step"):
        e=[]
        for n,kk,F,y,h,ne in R:
            if kk!=k: continue
            m,p,_=run(y,ne,F,mg_sim.px);i=F
            D=ndi.distance_transform_edt(F)[F];f=lambda q:(np.sqrt((((q[i]-np.median(q[i]))-(h[i]-np.median(h[i])))**2).mean()),np.polyfit(h[i],q[i],1)[0] if k!="flat" else np.median(q[i][D>.7*D.max()])-np.median(q[i][D<6]))
            e.append([*f(m),*f(p)])
        print("real-texture",k,"classic rmse %.2f %s %.2f | net rmse %.2f, %.2f"%(*np.median(e,0)[:1],"false dome mm" if k=="flat" else "gain",*np.median(e,0)[1:]))
