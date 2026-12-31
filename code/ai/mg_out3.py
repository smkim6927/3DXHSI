from mg_spec import *
import json,base64
from coltest import rgb as nat
from real_capture_figure import plt
from real_depth import write_ply
O_="/root/cap/out/";S=np.load(O_+"spec.npz");A=S["A"];cal=json.load(open(O_+"cal.json"));z=np.load(O_+"depth.npz");fu=np.load(O_+"fused.npz")
import mg_prep as mp
KO=dict(sun="주황 해",tree="나무",star="파란 별",rainbow="무지개",tulip="튤립",ysun="노란 해",flower="노란 꽃",duckhat="모자 오리",duckbow="리본 오리",ballon="풍선",lolipop="막대사탕",basket="과일 바구니",sunflower="해바라기",paw="발바닥")
vis=(wl>=500)&(wl<=750);inv=smooth_inverse(A,10.);mm=cal["Z"]["8"]*.0024/cal["f"];D="/mnt/project-files/mta-setup/magnets_1230/";os.makedirs(D+"ply",exist_ok=True)
gs=lambda m,F,s:np.where(F,ndi.gaussian_filter(np.where(F,m,0),s)/np.maximum(ndi.gaussian_filter(F*1.,s),1e-6),np.nan)
natc={};RN=np.load("/root/ai/real.npz")
T_=lambda y:None
from skimage import color
from coltest import X as CX,Y as CY,Z as CZ
def natural(y,F):
    c=np.maximum(inv@ndi.gaussian_filter(y,(0,.6,.6)).reshape(36,-1),0);T=np.stack([(M[:,None]*c).sum(0)/M.sum()*k for M,k in((CX,.9505),(CY,1),(CZ,1.089))],-1);T/=np.percentile(T[F.ravel(),1],98)
    return np.clip(color.xyz2rgb(np.clip(T,0,1.2)[None])[0],0,1).reshape(221,221,3)
save={"wavelength_nm":wl[vis]};dep={"mm_per_px":mm};web=[]
fig=plt.figure(figsize=(3,3),layout="constrained");gr=fig.add_gridspec(7,8)
for k,(o,ko) in enumerate(KO.items()):
    n=f"8_{o}_up";q=np.load(O_+f"p_{n}.npz");F=q["F"];y=q["y"].astype("f4")
    c=np.maximum(inv@y.reshape(36,-1),0)[vis].T.reshape(221,221,-1);save[o]=c.astype("f2");w=wl[vis];natc[o]=natural(y,F)
    rgb=np.stack([c[...,(w>=a)&(w<=b)].mean(-1) for a,b in((620,680),(550,590),(500,520))],-1);rgb=np.clip(rgb/max(np.percentile(rgb[F],99.5),.3),0,1)**(1/1.8)
    if 'duck' in o: rgb0=rgb
    d1=np.full(F.shape,np.nan);v=z["all|"+n]/cal["px"]["8"];d1[F]=v-np.median(v);d1=gs(d1,F,1.2)
    f=RN[n+'_h'].astype(float);FF=RN[n+'_F'];f=np.where(FF,f-np.median(f[FF]),np.nan);print(o,np.nanpercentile(f,[0.5,99.5]).round(2));d6=gs(f,FF,.8);dep[o+"_one"]=d1.astype("f4");dep[o+"_ai"]=d6.astype("f4")
    ii,jj=np.where(FF);write_ply("/root/cap/"+f"{o}.ply",np.c_[(jj-110)*mm,(110-ii)*mm,d6[FF]],(rgb[FF]*255).astype(int))
    i0,i1,j0,j1=ii.min(),ii.max(),jj.min(),jj.max();cy,cx=(i0+i1)//2,(j0+j1)//2;r=max(i1-i0,j1-j0)//2+6
    sl=np.s_[max(cy-r,0):cy+r,max(cx-r,0):cx+r]
    r0,c0=k//2,(k%2)*4
    for j,(im,t) in enumerate(((rgb,ko),(d1,"깊이: 사진 1장"),(d6,f"깊이: 사진 {int(fu[o+'_n'])}장 합침"))):
        ax=fig.add_subplot(gr[r0,c0+j]);h=ax.imshow(im[sl],cmap="Blues_r",vmin=-3,vmax=3);ax.axis("off");ax.set_title(t,fontsize=12)
    ax=fig.add_subplot(gr[r0,c0+3],projection="3d");gy,gx=np.mgrid[:221,:221];X=(gx-cx)*mm;Yy=(cy-gy)*mm
    lo=np.nanpercentile(d6,2);Z=np.where(FF,np.maximum(d6,lo),np.nan);gzy,gzx=np.gradient(np.where(FF,Z,lo),mm);nz=1/np.sqrt(1+gzx**2+gzy**2);sh=np.clip(.45+.6*(nz*.75+gzx*nz*.45+gzy*nz*.45),.25,1.15)
    col=np.clip(rgb*sh[...,None],0,1);ax.plot_surface(X[sl],Z[sl],Yy[sl],facecolors=col[sl],rstride=1,cstride=1,linewidth=0,antialiased=False,shade=False)
    ax.view_init(elev=22,azim=62);ax.invert_xaxis();L=r*mm;ax.set_xlim(L,-L);ax.set_zlim(-L,L);ax.set_ylim(-3,5);ax.set_box_aspect((2*L,8,2*L),zoom=1.5);ax.axis("off");ax.set_title("3D (비스듬히)",fontsize=12)
    s2=np.s_[::2,::2]
    enc=lambda a:base64.b64encode(a.tobytes()).decode()
    sq=lambda m:enc(np.where(np.isfinite(m),np.clip(np.round(m*36)+128,1,255),0).astype("u1")[s2])
    cc=ndi.gaussian_filter(natc[o],(.8,.8,0));web.append(dict(id=o,name=ko,n=int(fu[o+"_n"]),cx=int(cx)//2,cy=int(cy)//2,r=int(r)//2,one=sq(gs(d1,F,1.6)),six=sq(d6),rgb=enc((cc*255).astype("u1")[s2])))
json.dump([dict(mm=mm*2,size=111,items=web)],open("/home/user/viewer/web.json","w"),ensure_ascii=False)
plt.close("all");src=open("/root/w/plan4.py").read();ns={};exec(src[:src.index("fig=plt.figure")],ns)
al=dict(ballon="balloon",lolipop="lolli",ysun="ysun",rainbow="rain",sunflower="sunfl",sun="osun",duckhat="hat",duckbow="bow")
np.savez_compressed("/mnt/project-files/mta-setup/ai_test_1231/depth_ai_mm.npz",**{k:v for k,v in dep.items() if k.endswith("_ai") or k=="mm_per_px"})
fig,ax=plt.subplots(8,8,figsize=(19,21),gridspec_kw=dict(width_ratios=[.55]+[1]*7),layout="constrained")
for b in(0,4):
    for i,t in enumerate(("실제 모습\n(휴대폰)","복원한 색","복원한 깊이\n(밝을수록 앞)","복원한 3D\n(비스듬히)")): ax[b+i,0].text(.5,.5,t,ha="center",va="center",fontsize=17)
for a in ax.ravel(): a.axis("off")
for k,(o,ko) in enumerate(KO.items()):
    b,j=(k//7)*4,k%7+1;d=dep[o+"_ai"];F=np.isfinite(d);ii,jj=np.where(F);cy,cx=(ii.min()+ii.max())//2,(jj.min()+jj.max())//2;r=max(np.ptp(ii),np.ptp(jj))//2+6;sl=np.s_[max(cy-r,0):cy+r,max(cx-r,0):cx+r]
    ax[b,j].imshow(ns["C"][al.get(o,o)]);ax[b,j].set_title(ko,fontsize=19);ax[b+1,j].imshow(natc[o][sl]);ax[b+2,j].imshow(d[sl],cmap="Blues_r",vmin=-2.5,vmax=2.5)
    g=ax[b+3,j].get_subplotspec();ax[b+3,j].remove();a=fig.add_subplot(g,projection="3d");gy,gx=np.mgrid[:221,:221];X=(gx-cx)*mm;Yy=(cy-gy)*mm;lo=np.nanpercentile(d,1);Z=np.where(F,np.maximum(d,lo),np.nan)
    q,p=np.gradient(ndi.gaussian_filter(np.where(F,Z,lo),.7),mm);nz=1/np.sqrt(1+p**2+q**2);sh=np.clip(.45+.6*(nz*.75+p*nz*.5+q*nz*.5),.3,1.15);c=np.clip(ndi.gaussian_filter(natc[o],(.8,.8,0))*sh[...,None],0,1)
    a.plot_surface(X[sl],Z[sl],Yy[sl],facecolors=c[sl],rstride=1,cstride=1,linewidth=0,antialiased=False,shade=False);a.view_init(elev=25,azim=58);L=r*mm;a.set_xlim(L,-L);a.set_zlim(-L,L);a.set_ylim(-3,5);a.set_box_aspect((2*L,8,2*L),zoom=1.3);a.axis("off")
fig.savefig("/mnt/project-files/mta-setup/ai_test_1231/magnets_all_ai.png",dpi=90)
