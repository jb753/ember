"""The one-and-a-half stage turbine of examples/run_stage.py, up to its first guess, and its performance as that example works it out"""
import os,re,numpy as np
import ember.average,ember.cut,ember.grid
def edge(x,y):
    """Trailing edge of a closed section, last point the first again: angle turned from the middle of its round part, at every node, and the centre and radius of that"""
    P=np.stack([x,y],1)[:-1].astype("f8"); n=len(P); d=np.roll(P,-1,0)-P; a=np.arctan2(d[:,1],d[:,0]); turn=np.degrees(np.angle(np.exp(1j*(a-np.roll(a,1))))); i=int(np.argmax(P[:,0])); lo=hi=i  # Turn at each node
    while abs(turn[(lo-1)%n])>7: lo-=1
    while abs(turn[(hi+1)%n])>7: hi+=1
    k=np.arange(lo-12,hi+13); t=np.abs(turn[k%n])*((k>=lo)&(k<=hi)); c=np.cumsum(t)-.5*t; ang=np.full(n,999.); ang[k%n]=c-c[-1]/2; q=P[np.arange(lo,hi+1)%n]; A=np.c_[2*q,np.ones(len(q))]; z=np.linalg.lstsq(A,(q**2).sum(1),rcond=None)[0]; return ang,z[:2],np.sqrt(z[2]+z[0]**2+z[1]**2),k%n
def kink(rows,amount,at):
    """Flatten the back of every round trailing edge, between the nodes where the wall has turned `at` degrees either side of its middle, by this fraction of the way to a straight base. Leaves a corner at each. The mesh round the blade follows, less and less to its outer edge"""
    for O,gap in rows:
        new=[]; most=0
        for b,j0 in ((O,0),)+(((gap,O.nj-gap.nj),) if gap is not None else ()):
            x,rt,r=(np.array(v,"f8") for v in (b.x,b.r*b.t,b.r))
            for j in range(b.nj):
                xs,ys=np.asarray(O.x[:,j+j0,0],"f8"),np.asarray(O.r[:,j+j0,0]*O.t[:,j+j0,0],"f8"); ang,_,_,k=edge(xs,ys); i0,i1=(int(np.argmin(abs(ang[k]-w))) for w in (-at,at)); P=np.stack([xs[k],ys[k]],1); s=np.r_[0,np.cumsum(np.hypot(*np.diff(P[i0:i1+1],axis=0).T))]; s/=s[-1]
                move=np.zeros((b.ni,2)); move[k[i0:i1+1]]=amount*(P[i0]+(P[i1]-P[i0])*s[:,None]-P[i0:i1+1]); move[-1]=move[0]; w=np.cumsum(np.hypot(np.diff(x[:,j],axis=1,prepend=x[:,j,:1]),np.diff(rt[:,j],axis=1,prepend=rt[:,j,:1])),1); w=w/w[:,-1:]; w=1-w if np.hypot(x[:,j,0]-xs,rt[:,j,0]-ys).max()<np.hypot(x[:,j,-1]-xs,rt[:,j,-1]-ys).max() else w; most=max(most,np.hypot(*move.T).max()); x[:,j]+=move[:,:1]*w; rt[:,j]+=move[:,1:]*w
            new.append((b,x,rt/r))
        for b,x,t in new: b.set_x(x.astype("f4")); b.set_t(t.astype("f4"))
        turn=lambda j:np.round(np.degrees(np.abs(np.angle(np.exp(1j*np.diff(np.unwrap(np.arctan2(np.diff(O.r[:,j,0]*O.t[:,j,0]),np.diff(O.x[:,j,0])))))))),0).max(); print("kink: moved up to %.3f mm; sharpest corner at mid-span %.0f degrees"%(1e3*most,turn(O.nj//2)))
def shut(grid):
    """The grid without the two blocks over the rotor's tip, whose blade then goes on to the casing"""
    O=grid[8]; del O.patches[next(i for i,q in enumerate(O.patches) if type(q).__name__=="PeriodicPatch" and tuple(q.ijk_lim_abs[2])==(0,0))]; return ember.grid.Grid([b for i,b in enumerate(grid) if i not in (16,17)])
def build(kinked=0.,at=45.,gap=True):
    """Grid with the first guess on it, by the example's own text without its plots"""
    t=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../examples/run_stage.py")).read(); t=t[:t.index("# Solution\n")]; a=t.index("fig, ax = plt.subplots()"); b=t.index("plt.show()",a)+len("plt.show()"); d=dict(shut=shut,change=lambda *rows:kinked and kink(rows,kinked,at)); t=(t[:a]+("" if gap else "grid=shut(grid); stator1,rotor,stator2=grid[:8],grid[8:16],grid[16:]\n")+"change((stator1[0],None),(rotor[0],rotor[8] if len(rotor)>8 else None),(stator2[0],None))"+t[b:]).replace("import matplotlib.pyplot as plt\n",""); exec(compile(t,"run_stage","exec"),d); return d["grid"]
names=("in","out","in over out","psi","pressure ratio","eta","loss 1","loss 3")
def perform(grid):
    """Mass flow in and out [kg/s], how far apart, stage loading, stage pressure ratio, stage efficiency, and entropy rises to behind the rotor and to the exit, over cp"""
    cp,gamma,U=1005.,1.4,2700.*2*np.pi/60*.365; A=ember.average; c=[ember.cut.structured_traverse(grid,[[x,.33],[x,.40]]) for x in (.13,.32,.45)]; Po,To=(np.array([float(A.mass_average(getattr(q,k),q)) for q in c]) for k in ("Po","To")); m=[float(A.flow_mass(q)*q.Nb) for q in (c[0],c[2])]
    ds=np.log(To[1:]/To[0])-(1-1/gamma)*np.log(Po[1:]/Po[0]); return (m[0],m[1],m[0]/m[1]-1,cp*(To[0]-To[1])/U**2,Po[0]/Po[1],(1-To[1]/To[0])/(1-(Po[1]/Po[0])**(1-1/gamma)),ds[0],ds[1])
if __name__=="__main__":
    # lisa.py '<spec>': n steps in place from the first guess, performance every `every`; kinked, at: see kink; gap=False: no gap over the rotor's tip; the rest of the spec goes to gridin.Implicit. Seconds include setting up, and not the performance
    import sys,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import gridin; kw=eval("dict(%s)"%(sys.argv[1] if len(sys.argv)>1 else "")); n=kw.pop("n",180); every=kw.pop("every",10); save=kw.pop("save",None); g=build(kw.pop("kinked",0.),kw.pop("at",45.),kw.pop("gap",True)); t=time.perf_counter(); q=gridin.Implicit(g,**kw); T=time.perf_counter()-t
    print("%d nodes, set up %.2f s"%(q.n,T)); print("%5s %7s "%("step","s")+" ".join("%14s"%k for k in names))
    for i in range(n):
        t=time.perf_counter(); q.advance(); T+=time.perf_counter()-t
        if (i+1)%every: continue
        g.update_cached_conserved()
        if not all(np.isfinite(b.conserved_nd).all() and b.conserved_nd[...,0].min()>0 for b in g): print("DIVERGED by step",i+1); break
        print("%5d %7.1f "%(i+1,T)+" ".join("%14.5f"%v for v in perform(g)),flush=True)
    print("parts, s a step:",*["%s %.3f"%(k,v/q.i) for k,v in sorted(q.tt.items(),key=lambda z:-z[1])])
    if save: g.write_emb(save)
