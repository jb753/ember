"""check_smooth.py [grid.emb]: `smooth` of `gridin.c` against the package's `smooth3d_adaptive`, on rough random fields and on the blocks of a grid, and their time"""
import sys,time,ctypes as C,numpy as np,ember.fortran,ember.grid,gridin; from gridin import lib,p,f
def both(U,P,T,sf4,sf2,cap):
    n=U.shape[:3]; out=np.empty_like(U); lib.smooth(*n,p(U),p(P),p(T),f(sf4),f(sf2),f(cap),p(out)); ref=np.empty_like(U)
    for c in range(5): d=np.empty(n,"f4",order="F"); ember.fortran.smooth3d_adaptive(x=U[...,c:c+1].copy(order="F"),p=P,t=T,sf4=sf4,sf2p=sf2,sf2t=sf2,sf2n=np.empty((*n,3),"f4",order="F"),dx=d,s2max=cap); ref[...,c]=d
    return out,ref
rng=np.random.default_rng(0); worst=0.
for n in ((5,5,5),(6,5,7),(5,8,6),(17,9,11),(40,23,6)):
    for sf4,sf2,cap in ((.005,1.,.25),(.3,1.,.25),(.01,0.,.25),(0.,.5,1e30)):
        U,P,T=(np.asfortranarray(1+w*rng.random((*n,*e),dtype="f4")) for w,e in ((1.,(5,)),(3.,()),(.2,()))); a,b=both(U,P,T,sf4,sf2,cap); worst=max(worst,float(np.abs(a-b).max()/np.abs(b).max()))
print("random fields: largest difference over largest change %.1e"%worst)
if len(sys.argv)>1:
    g=ember.grid.Grid.read_emb(sys.argv[1]); g.update_cached_conserved(); q=[(np.asfortranarray(b.conserved_nd),np.asfortranarray(b.P_nd),np.asfortranarray(b.T_nd)) for b in g]
    v=[(np.abs(x[0]).max(),*both(*x,.005,1.,.25)) for x in q]; print("grid: largest difference over the largest of the flow in each block %.1e, and that of the change %.1e"%(max(np.abs(a-b).max()/u for u,a,b in v),max(np.abs(b).max()/u for u,a,b in v)))
    w=[(x[0].copy(order="F"),np.empty((*x[0].shape[:3],3),"f4",order="F"),np.empty(x[0].shape[:3],"f4",order="F")) for x in q]; t=[[],[]]
    for _ in range(8):
        t0=time.perf_counter(); [lib.smooth(*x[1].shape,p(x[0]),p(x[1]),p(x[2]),f(.005),f(1.),f(.25),p(y[0])) for x,y in zip(q,w)]; t1=time.perf_counter()
        [ember.fortran.smooth3d_adaptive(x=y[0],p=x[1],t=x[2],sf4=.005,sf2p=1.,sf2t=1.,sf2n=y[1],dx=y[2],s2max=.25) for x,y in zip(q,w)]; t[0].append(t1-t0); t[1].append(time.perf_counter()-t1)
    print("ms: here %.1f, package %.1f"%tuple(1e3*np.median(v) for v in t))
