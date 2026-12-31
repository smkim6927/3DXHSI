import os
from evalnet import *
import mg_val as V
from mg_solve import O_
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
ns={};exec(open("/root/w/plan4.py").read().split("fig=plt.figure")[0],ns)
plt.rcParams["axes.unicode_minus"]=False
q=np.load("te_small.npz");k=np.load("kfin_syn.npz");Bt=np.linalg.qr(B)[0];Bt=Bt*np.sign(Bt[:,:1].sum(0)+1e-9);inv=smooth_inverse(A,10.);res=[];M=[]
cosb=np.array([np.cos(np.pi*j*t) for j in range(6)]).T
for i in range(12):
    F=q["F"][i];y=q["y"][i].astype("f4");m,h,s=run(y,q["ne"][i],F,q["pm"][i]);T=q["h"][i];S=q["tru"][i].astype(float)[v2][:,F];D=k["D"][i];sig=np.tensordot(Bt,k["C"][i],1)[:,F]
    sub=np.maximum(cosb@np.linalg.lstsq(B,sig,rcond=None)[0],0)[::2][v2];iv=np.maximum(inv@sig,0)[::2][v2];cl=np.maximum(inv@gs(y,1)[:,F],0)[::2][v2]
    res.append([*derr(D[F],T[F]),*derr(m[F],T[F]),*derr(h[F],T[F]),np.median(sam(sub,S)),np.median(sam(iv,S)),np.median(sam(cl,S)),np.median(sam(s[v2][:,F],S))]);M.append((y.mean(0),T,D,h,F))
R=np.array(res);np.set_printoptions(precision=2,suppress=True)
print("median rmse/gain/corr  NeRF",np.median(R[:,:3],0),"classic",np.median(R[:,3:6],0),"ours",np.median(R[:,6:9],0));print("SAM nerf-subspace, nerf-inverse, classic, ours",np.median(R[:,9:],0));print("ours better depth",(R[:,6]<R[:,0]).sum(),"colour",(R[:,12]<R[:,9:11].min(1)).sum(),"of 12; ratio",np.median(R[:,0]/R[:,6]))
o=np.argsort(R[:,0]);pick=[int(o[j]) for j in(1,4,7,10)]
fig,ax=plt.subplots(4,5,figsize=(15,10.5),gridspec_kw=dict(width_ratios=[.6]+[1]*4),layout="constrained")
for a in ax.ravel(): a.axis("off")
for r,l in enumerate(("MTA 사진\n(가상 물체)","정답 깊이","KPI-NeRF 방식\n(직접 만든 것)","우리 AI")): ax[r,0].text(.5,.5,l,ha="center",va="center",fontsize=17)
for c,i in enumerate(pick,1):
    im,T,D,h,F=M[i];n=lambda d:np.where(F,d-np.median(d[F]),np.nan);ax[0,c].imshow(im,cmap="gray")
    for r,d in((1,T),(2,D),(3,h)): ax[r,c].imshow(n(d),cmap="Blues_r",vmin=-2,vmax=2)
    ax[2,c].set_title(f"오차 {R[i,0]:.2f} mm",fontsize=15);ax[3,c].set_title(f"오차 {R[i,6]:.2f} mm",fontsize=15)
fig.savefig("kpi_syn.png",dpi=75)
if os.path.exists("kfin_real.npz"):
    K=np.load("kfin_real.npz");RN=np.load("real.npz")
    for n in K.files: V.z["kpi|"+n]=K[n][V.get(n)[1]];V.z["net|"+n]=RN[n+"_h"][RN[n+"_F"]]
    for o in("star","duckhat","duckbow","ysun"):
        a,b=f"8_{o}_up",f"10_{o}_up";w=V.al(a,b,1.139,0)[3]
        for kk in("kpi","net"):
            u=V.get(a,kk)[2];v=V.warp(b,w,kk);g=np.isfinite(u)&np.isfinite(v)&(u!=0);x,z_=u[g]-np.median(u[g]),v[g]-np.median(v[g]);print(o,kk,"8 vs 10cm corr %.2f sd %.2f mm relief %.2f"%(np.corrcoef(x,z_)[0,1],np.std(x-z_)/2**.5,x.std()))
    fig,ax=plt.subplots(3,5,figsize=(15,8.5),gridspec_kw=dict(width_ratios=[.6]+[1]*4),layout="constrained")
    for a in ax.ravel(): a.axis("off")
    for r,l in enumerate(("실제 모습","KPI-NeRF 방식\n(직접 만든 것)","우리 AI")): ax[r,0].text(.5,.5,l,ha="center",va="center",fontsize=17)
    for c,(o,p) in enumerate((("star","star"),("duckhat","hat"),("duckbow","bow"),("ysun","ysun")),1):
        ax[0,c].imshow(ns["C"][p]);n=f"8_{o}_up";F=RN[n+"_F"];i,j=np.where(F);s=np.s_[i.min():i.max()+1,j.min():j.max()+1]
        for r,d in((1,K[n]),(2,RN[n+"_h"])): ax[r,c].imshow(np.where(F,d-np.median(d[F]),np.nan)[s],cmap="Blues_r",vmin=-2.5,vmax=2.5)
    fig.savefig("kpi_real.png",dpi=75)
