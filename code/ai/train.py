from net import *
import time,sys
from concurrent.futures import ProcessPoolExecutor
def ld(k):
    d=dict(np.load(k+".npz"));n=len(d["F"])
    x=np.empty((n,43,128,128),"f2")
    for i in range(n): x[i]=inp(d["y"][i],d["ne"][i],d["F"][i],d["pm"][i])[0]
    return x,d["h"],d["tru"],d["F"]
if __name__=="__main__":
    T=float(sys.argv[1])*60;torch.manual_seed(0);rng=np.random.default_rng(0);t0=time.time()
    with ProcessPoolExecutor(2) as ex: va=ld("va");tr=ld("tr")
    print("loaded",time.time()-t0,flush=True);net=Net();print(sum(p.numel() for p in net.parameters()));v=torch.tensor(V2)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-3);t0=time.time();k=0;L=[]
    def ev():
        net.eval();e=[];a=[]
        with torch.no_grad():
            for i in range(60):
                h,s=net(torch.tensor(va[0][i:i+1].astype("f4")));F=va[3][i];p=h[0].numpy()[F];t=va[1][i][F];p=p-np.median(p);t=t-np.median(t);e.append(np.sqrt(((p-t)**2).mean()))
                P=s[0].numpy()[V2][:,F];Q=va[2][i][V2][:,F].astype(float);a.append(np.median(np.degrees(np.arccos(np.clip((P*Q).sum(0)/np.maximum(np.linalg.norm(P,axis=0)*np.linalg.norm(Q,axis=0),1e-9),-1,1)))))
        net.train();return np.median(e),np.median(a)
    best=9
    while True:
        el=time.time()-t0
        if el>T: break
        for gq in opt.param_groups: gq["lr"]=2e-3*min(1,(k+1)/100)*(.5+.5*np.cos(np.pi*el/T))+2e-5
        i=np.sort(rng.choice(len(tr[3]),8,replace=False));x,h,s,F=[torch.tensor(q[i].astype("f4")) for q in tr]
        o=rng.integers(8)
        if o&1: x,h,s,F=[torch.flip(q,[-1]) for q in(x,h,s,F)]
        if o&2: x,h,s,F=[torch.flip(q,[-2]) for q in(x,h,s,F)]
        if o&4:
            x,h,s,F=[q.transpose(-1,-2) for q in(x,h,s,F)];x=x[:,[0,2,1,4,3]+list(range(5,43))]
        ph,ps=net(x);l1=dep(ph,h,F);l2=ang(ps,s,F,v)+.3*ang(ps,s,F,slice(None));l=l1*2+l2
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();L.append((l1.item(),l2.item()));k+=1
        if k%100==0:
            m=ev();print(k,round(el),np.mean(L[-100:],0).round(4),"val depth rmse %.3f sam %.2f"%m,flush=True)
            if m[0]/.36+m[1]/3.75<best: best=m[0]/.36+m[1]/3.75;torch.save(net.state_dict(),"net.pt")
