from mg_spec import *
import json,base64
from real_capture_figure import plt
from real_depth import write_ply
O_="/root/cap/out/";S=np.load(O_+"spec.npz");A=S["A"];cal=json.load(open(O_+"cal.json"));z=np.load(O_+"depth.npz");fu=np.load(O_+"fused.npz")
KO=dict(sun="주황 해",tree="나무",star="파란 별",rainbow="무지개",tulip="튤립",ysun="노란 해",flower="노란 꽃",duckhat="모자 오리",duckbow="리본 오리",ballon="풍선",lolipop="막대사탕",basket="과일 바구니",sunflower="해바라기",paw="발바닥")
vis=(wl>=500)&(wl<=750);inv=smooth_inverse(A,10.);mm=cal["Z"]["8"]*.0024/cal["f"];D="/mnt/project-files/mta-setup/magnets_1230/";os.makedirs(D+"ply",exist_ok=True)
gs=lambda m,F,s:np.where(F,ndi.gaussian_filter(np.where(F,m,0),s)/np.maximum(ndi.gaussian_filter(F*1.,s),1e-6),np.nan)
save={"wavelength_nm":wl[vis]};dep={"mm_per_px":mm};web=[]
fig=plt.figure(figsize=(19,22),layout="constrained");gr=fig.add_gridspec(7,8)
for k,(o,ko) in enumerate(KO.items()):
    n=f"8_{o}_up";q=np.load(O_+f"p_{n}.npz");F=q["F"];y=q["y"].astype("f4")
    c=np.maximum(inv@y.reshape(36,-1),0)[vis].T.reshape(221,221,-1);save[o]=c.astype("f2");w=wl[vis]
    rgb=np.stack([c[...,(w>=a)&(w<=b)].mean(-1) for a,b in((620,680),(550,590),(500,520))],-1);rgb=np.clip(rgb/max(np.percentile(rgb[F],99.5),.3),0,1)**(1/1.8)
    d1=np.full(F.shape,np.nan);v=z["all|"+n]/cal["px"]["8"];d1[F]=v-np.median(v);d1=gs(d1,F,1.2)
    f=fu[o];FF=np.isfinite(f);d6=gs(f,FF,1.2);dep[o+"_one"]=d1.astype("f4");dep[o+"_fused"]=d6.astype("f4")
    ii,jj=np.where(FF);write_ply(D+f"ply/{o}.ply",np.c_[(jj-110)*mm,(110-ii)*mm,d6[FF]],(rgb[FF]*255).astype(int))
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
    sq=lambda m:enc(np.where(np.isfinite(m),np.clip(np.round(m*20)+128,1,255),0).astype("u1")[s2])
    cc=ndi.gaussian_filter(rgb,(.6,.6,0));web.append(dict(id=o,name=ko,n=int(fu[o+"_n"]),cx=int(cx)//2,cy=int(cy)//2,r=int(r)//2,one=sq(d1),six=sq(d6),rgb=enc((cc*255).astype("u1")[s2])))
cb=fig.colorbar(h,ax=fig.axes,shrink=.25,location="bottom",aspect=40);cb.set_label("가운데값보다 얼마나 앞에 있나 (mm, 밝을수록 카메라에 가까움)",fontsize=12)
fig.savefig(D+"magnets_3d.png",dpi=100,bbox_inches="tight");np.savez_compressed(D+"cubes_500_750.npz",**save);np.savez_compressed(D+"depth_mm.npz",**dep);json.dump(dict(mm=mm*2,size=111,items=web),open("/root/cap/web.json","w"),ensure_ascii=False)
print({o:round(float(np.ptp(np.nanpercentile(dep[o+"_fused"],[2,98]))),1) for o in KO})
