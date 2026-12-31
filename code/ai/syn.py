"""random magnet-like scenes with known depth (mm) and reflectance, rendered through the measured 36-filter camera model"""
import os,sys;os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np,scipy.ndimage as ndi
c=np.arange(6)-2.5;OFF=-np.stack(np.meshgrid(c,c,indexing="ij"),-1).reshape(36,2)
S_=np.load("/root/cap/out/spec.npz");A=S_["A"].astype("f8");wl=S_["wl"];vis=(wl>=500)&(wl<=750)
t=(wl-400)/600;B=A@np.array([np.cos(np.pi*j*t) for j in range(6)]).T;U=np.linalg.qr(B)[0];PR=(U@U.T).astype("f4");HP=8;N=128
Z=np.load("/mnt/project-files/mta-setup/data/usgs_reflectance_400_1000.npz");X=np.clip(Z["X"],0,1)
POOL={False:X[~Z["is_test"]],True:X[Z["is_test"]]}
yy,xx=np.mgrid[:N,:N].astype("f4")
gs=lambda a,s:ndi.gaussian_filter(a,(0,s,s) if a.ndim==3 else s)
def spec(r,test):
    P=POOL[test]
    if r.random()<.45: s=r.dirichlet([.7]*3)@P[r.integers(len(P),size=3)]
    else:   # pigment-like: smooth edges and bumps
        s=np.full(61,r.uniform(.03,.3))
        for _ in range(r.integers(1,3)):
            e=r.uniform(430,720);w=r.uniform(8,35);s=s+r.uniform(.2,.8)*(1/(1+np.exp(-(wl-e)/w)) if r.random()<.6 else np.exp(-.5*((wl-e)/(2*w))**2))
        s=s+r.uniform(0,.5)*(1/(1+np.exp(-(wl-r.uniform(690,800))/25)))
    return np.clip(s*r.uniform(.6,1.1)/max(s.max(),.25),.01,1)
def blob(r,cy,cx,R):
    k=np.arange(2,9);a=r.normal(size=(2,7))*r.uniform(0,.13)/np.sqrt(k-1);th=np.arctan2(yy-cy,xx-cx);q=1+(a[0]@np.cos(k[:,None]*th.ravel())+a[1]@np.sin(k[:,None]*th.ravel())).reshape(N,N)
    asp=r.uniform(.7,1.4);phi=r.uniform(0,np.pi);u=(xx-cx)*np.cos(phi)+(yy-cy)*np.sin(phi);v=-(xx-cx)*np.sin(phi)+(yy-cy)*np.cos(phi)
    return np.hypot(u/np.sqrt(asp),v*np.sqrt(asp))<R*np.maximum(q,.3)
def dome(F,h,p):
    D=ndi.distance_transform_edt(F);u=np.clip(D/max(D.max(),1),0,1);return h*np.power(1-(1-u)**2,p)*F
def scene(seed,test=False,extra=True):
    r=np.random.default_rng(seed);F=blob(r,64+r.uniform(-6,6),64+r.uniform(-6,6),r.uniform(28,48))
    F&=(np.minimum(np.minimum(yy,xx),N-1-np.maximum(yy,xx))>6)
    h=dome(F,r.uniform(.5,4.5),r.uniform(.4,1.2));lab=np.zeros((N,N),int);sp=[spec(r,test)]
    for _ in range(r.integers(0,7)):
        i=r.integers(F.sum());cy,cx=np.argwhere(F)[i];M=blob(r,cy,cx,r.uniform(4,20))&F
        if M.sum()<12: continue
        z=r.random()
        if z<.7: h=h+dome(M,r.uniform(.2,2.2)*(1 if r.random()<.8 else -.6),r.uniform(.4,1.2))
        if z>.25: sp.append(spec(r,test));lab[M]=len(sp)-1
    if r.random()<.5: h=h+F*r.uniform(.05,.35)*ndi.gaussian_filter(r.normal(size=(N,N)),s:=r.uniform(2,6))*s*3.5
    h=ndi.gaussian_filter(h,.8);edge=r.uniform(.5,3);H=np.where(F,h,-edge)
    gy,gx=np.gradient(ndi.gaussian_filter(np.where(F,h,-edge),1.2)/.168);az=r.uniform(0,2*np.pi);el=r.uniform(.5,1.2);n=1/np.sqrt(1+gy**2+gx**2)
    sh=np.clip((np.sin(el)-np.cos(el)*(np.sin(az)*gy+np.cos(az)*gx))*n,.05,None);sh=.25+.75*sh/np.sin(el);sh=np.clip(sh,.05,1.8)
    sh*=1+.25*np.cos(az+1)*(xx-64)/64+.03*ndi.gaussian_filter(r.normal(size=(N,N)),1)*3.5*r.uniform(0,1.5)
    sp=np.array(sp);At=A*(1+.03*np.array([ndi.gaussian_filter1d(e,6)*4.6 for e in r.normal(size=(36,61))]));At/=At.sum(1,keepdims=True)/(1+.004*r.normal(size=(36,1)))
    W=np.eye(len(sp))[lab].transpose(2,0,1)*F;paper=np.full(61,r.uniform(.03,.35))
    refl=np.concatenate([sp,paper[None]]);W=np.concatenate([W,(~F)[None]*1.]);W=gs(W,.5)*sh
    I=np.tensordot(At@refl.T,W,1)                     # 36 x H x W, lens-centred view
    pm=r.uniform(.0150,.0275);d=ndi.gaussian_filter(H,.4)*pm;sg=r.uniform(.9,1.5);o=np.empty((36,N,N),"f4")
    js=r.normal(size=(36,2))*.006
    for v in range(36): o[v]=ndi.map_coordinates(ndi.gaussian_filter(I[v],sg),[yy-OFF[v,0]*d-js[v,0],xx-OFF[v,1]*d-js[v,1]],order=3,mode="nearest")
    st=r.uniform(.01,.12)*(.4+1.2*r.random((36,1,1)));o=o+st*gs(o,25)   # stray light
    o+=r.normal(size=o.shape)*np.sqrt(np.maximum(o,.002))*.012*r.uniform(.7,1.4)
    c=(W[:-1]*1.);tru=np.tensordot(sp.T,c,1)
    return feat(o,F)|dict(F=F,h=(h*F).astype("f4"),pm=pm,tru=tru[::2].astype("f2"))
def feat(y,F):
    """per-pixel normal equations of the parallax (row and column lenses), after removing spectrum"""
    pr=lambda X:np.tensordot(PR,X,1);hi=lambda X:X-gs(X,HP);M=pr(y);gy,gx=np.gradient(M,axis=1),np.gradient(M,axis=2)
    rest=lambda X:hi(X-pr(X));m=y.mean(0);D=rest(y);ty=rest(-OFF[:,0][:,None,None]*gy);tx=rest(-OFF[:,1][:,None,None]*gx)
    return pack(y,m,D,ty,tx)
def pack(y,m,D,ty,tx):
    w=1/np.maximum(m,.05)
    return dict(y=y.astype("f2"),ne=(np.stack([(ty*D).sum(0),(tx*D).sum(0),(ty*ty).sum(0),(tx*tx).sum(0),(ty*tx).sum(0)])*w).astype("f4"))
def batch(a):
    s,n,test=a;R=[scene(s+i,test) for i in range(n)];return {k:np.stack([q[k] for q in R]) for k in R[0]}
if __name__=="__main__":
    import time;from concurrent.futures import ProcessPoolExecutor
    t0=time.time();tr=[(1000+i*20,20,False) for i in range(int(sys.argv[1])//20)];te=[(900000+i*20,20,False) for i in range(3)]+[(800000+i*20,20,True) for i in range(6)]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(batch,tr+te))
    cat=lambda L:{k:np.concatenate([q[k] for q in L]) for k in L[0]}
    n=len(tr);np.savez("tr.npz",**cat(R[:n]));np.savez("va.npz",**cat(R[n:n+3]));np.savez("te.npz",**cat(R[n+3:]));print(time.time()-t0)
