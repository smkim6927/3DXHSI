from kpv import *
from concurrent.futures import ProcessPoolExecutor
def jv(a):
    s,kw=a;q=scene(s,False);F=q["F"];D,C,e,k=fit(q["y"],F,q["pm"],b0=1.,**kw);m=mapd(q["ne"],F,30.)[2]/q["pm"];return kw,s,k,round(e,4),np.round(derr(D[F],q["h"][F]),2),"classic",np.round(derr(m,q["h"][F]),2)
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(jv,[(s,k) for k in(dict(T=200,tv=1e-3),dict(T=200,tv=2e-4)) for s in(900003,900005)]): print(*r,flush=True)
