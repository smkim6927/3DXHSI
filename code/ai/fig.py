from evalnet import run
import numpy as np,scipy.ndimage as ndi,json,sys
from syn import wl,vis
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
import mg_val as V
from mg_solve import OBJ,O_,NAMES
R=np.load("real.npz");cal=json.load(open(O_+"cal.json"))["px"]
# ablation: no parallax evidence at all -> what the network invents from the outline and shading
pr=[];rl=[]
A0={}
for o in OBJ:
    n=f"8_{o}_up";z=np.load(O_+f"p_{n}.npz");F=z["F"]
    ne=np.zeros((5,)+F.shape,"f4");ne[2:4,F]=np.stack([(z["ty"]**2).sum(0),(z["tx"]**2).sum(0)])*z["W"]
    _,h0,_=run(z["y"].astype("f4"),ne,F,cal["8"]);h=R[n+"_h"];pr.append((h0[F].std(),h[F].std(),np.corrcoef(h0[F],h[F])[0,1]));A0[o]=h0
print("no-parallax relief sd vs full, corr",np.median(pr,0).round(2));print(np.round(pr,2).tolist())
# hat duck face minus arms, using the same regions as mg_reg
KO=dict(sun="주황 해",star="파란 별",duckhat="모자 오리",duckbow="리본 오리",ysun="노란 해",flower="노란 꽃",tree="나무",paw="발바닥")
src=open("/root/w/plan4.py").read();ns={};exec(src[:src.index("fig=plt.figure")],ns)
al=dict(sun="osun",duckhat="hat",duckbow="bow")
def shade(h,F):
    g=ndi.gaussian_filter(np.where(F,h-np.median(h[F]),np.median(h[F])*0-1.5),.7)/.168;gy,gx=np.gradient(g);n=1/np.sqrt(1+gy**2+gx**2);return np.where(F,np.clip((.75+.45*gy+.45*gx)*n,0,1.3),np.nan)
fig,ax=plt.subplots(5,9,figsize=(21,12),gridspec_kw=dict(width_ratios=[.6]+[1]*8),layout="constrained")
for i,t in enumerate(("실제 모습\n(휴대폰)","지금 방법\n깊이","AI\n깊이","지금 방법\n입체 느낌","AI\n입체 느낌")): ax[i,0].text(.5,.5,t,ha="center",va="center",fontsize=17);ax[i,0].axis("off")
for j,(o,k) in enumerate(KO.items(),1):
    n=f"8_{o}_up";F=R[n+"_F"];m,h=R[n+"_m"],R[n+"_h"];ii,jj=np.where(F);s=np.s_[max(ii.min()-4,0):ii.max()+5,max(jj.min()-4,0):jj.max()+5]
    ax[0,j].imshow(ns["C"][al.get(o,o)]);ax[0,j].set_title(k,fontsize=18)
    for i,q in((1,m),(2,h)): ax[i,j].imshow(np.where(F,q-np.median(q[F]),np.nan)[s],cmap="Blues_r",vmin=-2.5,vmax=2.5)
    for i,q in((3,m),(4,h)): ax[i,j].imshow(shade(q,F)[s],cmap="gray",vmin=0,vmax=1.3)
    for i in range(5): ax[i,j].axis("off")
fig.savefig("ai_depth.png",dpi=75)
# colour: does yellow come back?
T={}
for o in("sun","tree","ysun"):
    n=f"8_{o}_up";s=R[n+"_s"].astype(float);F=R[n+"_F"];M=ndi.binary_erosion(F,iterations=6);D=ndi.distance_transform_edt(F);C=D>.6*D.max();x=s[:,C].mean(1);print(o,"centre spectrum /max",dict(zip(wl[::2][::3].astype(int),(x/x[(wl[::2]<760)].max()).round(2)[::3])))
