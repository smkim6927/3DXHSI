from evalnet import *
from scipy.stats import spearmanr
# (a) predicted depth uncertainty with / without accounting for unknown spectrum, against true error
d=dict(np.load("te.npz"));hi=lambda X:X-gs(X,HP);res=[];sc=[];edge=[]
b=np.load("best.npz");inv=smooth_inverse(A,float(b["sl"]))
def f(i):
    F=d["F"][i];y=d["y"][i].astype("f4");M=np.tensordot(PR,y,1);gy,gx=np.gradient(M,axis=1),np.gradient(M,axis=2);w=1/np.maximum(y.mean(0),.05)
    t=hi(-OFF[:,0][:,None,None]*gy-OFF[:,1][:,None,None]*gx);pre=(t*t).sum(0)*w;ne=d["ne"][i];post=ne[2]+ne[3]+2*ne[4]
    s=lambda q:ndi.gaussian_filter(q*F,4)/np.maximum(ndi.gaussian_filter(F*1.,4),.1)
    return F,s(post),s(pre)
for i in range(len(d["F"])):
    F,post,pre=f(i);y=d["y"][i].astype("f4");m,h,_=run(y,d["ne"][i],F,d["pm"][i]);t=d["h"][i];I=ndi.binary_erosion(F,iterations=5)
    if I.sum()<400: continue
    r=[]
    for q in(m,h):
        e=q-t;e=np.abs(e-np.median(e[F]));e=ndi.gaussian_filter(e*F,2)/np.maximum(ndi.gaussian_filter(F*1.,2),.1);k=(slice(None,None,4),)*2;J=I[k]
        r+= [spearmanr(1/np.sqrt(post[k][J]),e[k][J])[0],spearmanr(1/np.sqrt(pre[k][J]),e[k][J])[0]]
    et=lambda q:np.sqrt((((q-t)[F]-np.median((q-t)[F]))**2).mean())
    res.append(r);sc.append((1/np.sqrt(np.median(post[F]))/d["pm"][i],1/np.sqrt(np.median(pre[F]))/d["pm"][i],et(m),et(h),np.median(post[F]/pre[F])))
res,sc=np.array(res),np.array(sc);print("within scene rank corr: classic(conf,texture) net(conf,texture)",np.median(res,0).round(2))
print("across scenes: classic conf %.2f texture %.2f | net conf %.2f texture %.2f"%tuple(spearmanr(sc[:,a],sc[:,b_])[0] for b_ in(2,3) for a in(0,1)))
o=np.argsort(sc[:,0]);n=len(o)//3;print("net/classic rmse by predicted-confusion third:",[(sc[q,2].mean().round(2),sc[q,3].mean().round(2)) for q in(o[:n],o[n:2*n],o[2*n:])]);print("fraction kept after spectrum unknown p10/50/90",np.percentile(sc[:,4],[10,50,90]).round(2))
np.savez("conf.npz",res=res,sc=sc)
# (b) light: how visible is yellow vs white per lens under halogen (estimated) and a white LED
from measured_phi import read_phi
from real_capture import MIRROR
Ph=read_phi("/mnt/project-files/mta-setup/data/phi_400_1000.csv")[1][MIRROR];L=S_["L"]
led=np.exp(-.5*((wl-450)/10)**2)+.65*np.exp(-.5*((wl-570)/55)**2);bb=lambda T:(wl/560.)**-5*(np.exp(1.43877e7/(560*T))-1)/(np.exp(1.43877e7/(wl*T))-1)
sg=lambda e,w,lo,hi_:lo+(hi_-lo)/(1+np.exp(-(wl-e)/w));yel=sg(505,12,.08,.85)
for k,l in(("measured halogen",L),("ideal 3000K",bb(3000)),("white LED",led),("half/half",L/L.sum()+led/led.sum())):
    a=Ph*l;y=(a@yel)/a.sum(1);y=y/y.mean();print(k,"yellow vs white lens spread sd %.3f, light below 500: %.2f"%(y.std(),((a*(wl<500)).sum(1)/a.sum(1)).mean()))
