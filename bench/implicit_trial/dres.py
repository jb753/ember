import sys,os; sys.path[:0]=["tests","tools"]; import numpy as np, logging; logging.disable(50)
from test_unstructured_solver import *; from ember.unstructured_solver import _alloc, _March
MODE=None
class D(_March):
    """mode 'before': delta joins the residual ahead of smoothing and multigrid; 'after': it skips them"""
    delta=None
    def _filter(s,x,*a,**k):
        if MODE and x is getattr(s,"state",None): return       # end-of-step filter dropped
        super()._filter(x,*a,**k)
    def fresh(s):
        if s.delta is None: s.delta=_alloc(*s.state.shape); s.tmp=_alloc(*s.state.shape); s.gq=_alloc(*s.state.shape)
        s.update_pressure(); s.tmp[:]=s.state; q,s.q=s.q,s.gq; s.smooth(s.tmp); s.q=q; np.subtract(s.tmp,s.state,out=s.delta)  # The sensor is on the pressure of this step, and the filter works in gq
    def advance(s):
        if MODE: s.fresh()
        super().advance()
    def improve_residual(s,k):
        if not MODE: return super().improve_residual(k)
        d=s.delta/(s.conf.cfl*s.dt_node)
        if MODE=="before": s.resid+=d; return super().improve_residual(k)
        out=super().improve_residual(k); out+=d; return out
def flow(shape,split,n,**c):
    m=D(make_duct(shape,split=split),UnstructuredSolver(**c))
    for _ in range(n):
        m.advance()
        if not m.P.min()>0: return None,m
    return m.P.astype(float)/((PO-P_OUT)/m.fluid.P_ref),m
if sys.argv[1]=="shift":
    split=sys.argv[2]=="tet"; plain=dict(n_levels=0,sf_resid=0.,cfl=2.); acc=dict(cfl=2.)
    MODE=None; ref,_=flow((25,9,9),split,3500,**plain)
    for MODE in (None,"before","after"):
        a,ma=flow((25,9,9),split,3500,**plain); b,mb=flow((25,9,9),split,1200,**acc)
        f=lambda m:"%.0e"%np.abs(m.cons-m.cons0).max()
        print(sys.argv[2],"MODE",MODE,"| plain vs today plain:","DIV" if a is None else "%.1e"%rms(a-ref),"| accel vs own plain:","DIV" if a is None or b is None else "%.1e"%rms(b-a),"| last change",f(ma),f(mb),flush=True)
else:
    from run_unstructured_duct import *; MODE=eval(sys.argv[2]); kw=eval("dict(%s)"%sys.argv[3]); split=kw.pop("which")=="tet"; n=kw.pop("n",400)
    m=D(unstructured_duct(build_duct_grid(100000),split),UnstructuredSolver(**kw)); H=[]
    for i in range(n):
        m.advance()
        if i%10==0:
            if not m.P.min()>0: print(sys.argv[2:],"DIV at",i); sys.exit()
            c=m.get_convergence(); H.append((i,c.mdot[1]/c.mdot[0]-1,c.s[1]-c.s[0],c.residual[4]))
    H=np.array(H); bad=np.flatnonzero((abs(H[:,1])>5e-4)|(abs(H[:,2]-H[-3:,2].mean())>1e-5)); k=bad[-1]+1
    print(sys.argv[2:],"settles",int(H[k,0]) if k<len(H)-3 else "NOT","s %.1e change %.1e"%(H[-1,2],H[-1,3]))
