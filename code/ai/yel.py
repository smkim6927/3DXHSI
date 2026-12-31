from mg_spec import *
S=np.load("/root/cap/out/spec.npz");A=S["A"];L=S["L"]
print("L",dict(zip(wl[::4].astype(int),(L[::4]/L.max()).round(2))))
# 1 linearity: photon transfer on white paper (difference of neighbouring pixels, high-pass)
for n in("8_white","10_white","13_white"):
    a=load(n);m=ndi.uniform_filter(a,15);h=a[1:-1,1:-1]*4-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:];h=h/np.sqrt(20);m=m[1:-1,1:-1]
    b=[];
    for lo in range(5,190,15):
        q=(m>lo)&(m<lo+15)
        if q.sum()>3000: b.append((lo+7,round(float((1.4826*np.median(np.abs(h[q]-np.median(h[q]))))**2),2),round(float(h[q].var()),2)))
    print(n,"mean, var(MAD), var:",b)
print("histogram gaps:",np.bincount(np.array(Image.open(D+"8_white.bmp").convert("L")).ravel(),minlength=256)[100:140])
# 2 gamma: how well do measured filters explain white, after undoing a gamma
for gm in(.4,.45,.6,.8,1,1.2):
    print("gamma",gm,"white LOO",[round(loo_error((yw[d]/yw[d].max())**(1/gm),P),1) for d in(8,10,13)])
# 3 lens signature of known-colour regions, relative to white, against idealised pigments
sg=lambda e,w,lo,hi:lo+(hi-lo)/(1+np.exp(-(wl-e)/w))
ideal=dict(yellow=sg(505,12,.08,.85),orange=sg(570,14,.06,.8),red=sg(605,12,.05,.75),green=.06+.35*np.exp(-.5*((wl-520)/35)**2)+.45/(1+np.exp(-(wl-720)/15)),blue=.1+.6*np.exp(-.5*((wl-470)/45)**2)+.5/(1+np.exp(-(wl-730)/15)))
def reg(n,box): 
    y=stack(n)/yw[8][:,None,None];return y[:,box[0],box[1]].reshape(36,-1).mean(1)
z=np.load("/root/cap/out/p_8_sun_up.npz")
def center(o,f): 
    F=np.load(f"/root/cap/out/p_8_{o}_up.npz")["F"];y=np.load(f"/root/cap/out/p_8_{o}_up.npz")["y"].astype(float);i,j=np.where(F);ci,cj=i.mean(),j.mean();r=np.hypot(*(np.mgrid[:221,:221]-np.array([ci,cj])[:,None,None]));q=F&f(r,np.ptp(i)/2);return y[:,q].mean(1)
M=dict(yellow=center("sun",lambda r,R:r<.25*R),yellow2=center("ysun",lambda r,R:r<.3*R),orange=center("sun",lambda r,R:(r>.75*R)&(r<.95*R)))
for k,y in M.items():
    p=A@ideal[k.rstrip("2")];y=y/y.mean();p=p/p.mean();print(k,"measured spread sd %.3f range %.2f-%.2f | ideal pigment sd %.3f range %.2f-%.2f | corr %.2f slope(meas on ideal) %.2f"%(y.std(),y.min(),y.max(),p.std(),p.min(),p.max(),np.corrcoef(y,p)[0,1],np.polyfit(p,y,1)[0]))
np.savez("/root/w/yel.npz",**M)
bl=(A*(wl<500)).sum(1);print("fraction of each lens signal below 500nm: min %.2f max %.2f sd %.3f; above 750: %.2f-%.2f"%(bl.min(),bl.max(),bl.std(),(A*(wl>750)).sum(1).min(),(A*(wl>750)).sum(1).max()))
