from mg_val import *
import json
if __name__=="__main__":
    px={int(k):v for k,v in json.load(open(O_+"cal.json"))["px"].items()}
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(job,["duckhat","duckbow","sun","ysun"]))
    for o,ref,q in R:
        F=np.isfinite(ref);D=ndi.distance_transform_edt(F);i,j=np.where(F);h=np.ptp(i);y=yy+H-i.min();x=xx+H
        if o=="duckhat": A=(y>.17*h)&(y<.38*h)&(D>12);Bs=dict(armL=(y>.38*h)&(y<.58*h)&(x<j.min()+28)&(D>4),armR=(y>.38*h)&(y<.58*h)&(x>j.max()-28)&(D>4))
        elif o=="duckbow": A=(y>.17*h)&(y<.38*h)&(D>12);Bs=dict(body=(y>.55*h)&(y<.8*h)&(D>12))
        else: r=np.hypot(yy+H-i.mean(),xx+H-j.mean());A=r<14;Bs=dict(petal=(r>.36*h)&F&(D>4))
        M={f"8_{o}_up":ref,**{n:w for n,(c,w) in q.items()}}
        for b,m in Bs.items():
            v={n:np.nanmedian(a[A&np.isfinite(a)])-np.nanmedian(a[m&np.isfinite(a)]) for n,a in M.items() if n not in BAD}
            P=np.array([px[int(n.split("_")[0])] for n in v]);V=np.array(list(v.values()))
            (t,c),*_=np.linalg.lstsq(np.c_[P,np.ones(len(P))],V,rcond=None);res=V-P*t-c;s=np.sqrt(res@res/(len(P)-2)*np.linalg.inv(np.c_[P,np.ones(len(P))].T@np.c_[P,np.ones(len(P))])[0,0])
            print(o,b,{n.replace(o+"_",""):round(k/px[int(n.split('_')[0])],1) for n,k in v.items()},"mean %.1f sd %.1f | distance-scaling part %.1f +- %.1f mm"%((V/P).mean(),(V/P).std(),t,s))
