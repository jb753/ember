import sys,os; B=os.path.dirname(os.path.abspath(__file__))+"/"; O=B; sys.path[:0]=[B]
exec(open(B+"mgl.py").read().split("if __name__")[0].replace("os.path.dirname(os.path.abspath(__file__))","'"+B[:-1]+"'").replace('S+"/mgl.so"','O+os.environ.get("SO","fast")+".so"'))
class Fine(C.Structure): _fields_=[("n",C.c_int)]+[(k,C.c_void_p) for k in "st mid nb rev g emT iw hide proj E Di X p x b".split()]
def al1(n,t="f4"):
    b=np.zeros(n+16,t); o=-b.ctypes.data%64//b.itemsize; return b[o:o+n]
class K(J):
    """J with the fine level by `fast.c`."""
    def setfast(s):
        n=s.r.size; st,nb=s.st,s.nb; L0=s.keep[0]; rev=s.rev; s1,mid=(np.empty(n+1,"i4") for _ in "ab"); order,place=(np.empty(nb.size,"i4") for _ in "ab"); ul.halves(ln(n),p(st),p(nb),p(s1),p(mid),p(order),p(place))
        E=al1(8*nb.size); E.reshape(-1,8)[:,1:4]=s.Sf[order,:3]; s.order=order
        s.fk=dict(st=s1,mid=mid,nb=nb[order],rev=place[rev[order]],g=L0["g"],emT=L0["em"][rev][order],iw=s.iw,hide=s.hide,proj=s.proj,E=E,Di=al1(40*n),X=al1(8*n),p=al1(8*n),x=al1(8*n)); s.fb=al1(8*n)
        s.Fi=Fine(n,*[C.c_void_p(s.fk[k].ctypes.data) if k in s.fk else None for k in "st mid nb rev g emT iw hide proj E Di X p x b".split()])
        s.La1=C.byref(s.La,C.sizeof(Lev)); assert s.proj.dtype==np.float32 and s.proj.flags.f_contiguous and s.proj.shape[:2]==(3,3)
    def fbuild(s,u0):
        lib.build(C.byref(s.Fi),s.La1,p(s.q),p(s.rho),p(s.a),p(s.r),f(s.Omega),f(s.gm1),p(u0),p(s.dt_node),f(s.icfl),f(s.w),f(s.ef),*s.viscous())
        for l in range(1,len(s.L)-1): lib.galerkin(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.La,(l+1)*C.sizeof(Lev)))
    def viscous(s): return None,None
    def frun(s,R,out): lib.run(C.byref(s.Fi),s.La1,len(s.L),p(R),p(s.r),f(s.Omega),p(s.fb),p(out))
def smoothing(m,kw):
    """Give `m` the smoothing of a run: `sf4`, `sf2`, `sf2_T` and `adaptive`, by default those of the structured solver"""
    import dataclasses; m.conf=dataclasses.replace(m.conf,**{b:kw[a] for a,b in (("sf4",)*2,("sf2",)*2,("sf2_T",)*2,("adaptive","adaptive_smoothing")) if a in kw})
def mk(cls,g,cfl=1000.,kind="ember",sig=.1,every=5):
    m=cls(g,UnstructuredSolver(cfl=1.,sf_resid=0.,n_levels=0)); m.ef=.05; m.cf=0.; m.ts=0.; m.every=every; m.report=(); m.setup(cfl,1.,1,(1.,)); m.setmg(kind,1,1,1.,1,3,.25,60,0)
    if hasattr(m,"setfast"): m.setfast()
    return m
class K1(K):
    """The whole step on the fast kernels, timed by part."""
    def tick(s,k): t=time.perf_counter(); s.tt[k]=s.tt.get(k,0.)+t-s.t0; s.t0=t
    def advance(s):
        s.t0=time.perf_counter()
        if s.i_step==0: s.tt={}; s.fresh(); s.tick("filter")
        s.state0[:]=s.state; s.tick("copy")
        if s.i_step in s.builds if isinstance(s.builds,(tuple,set)) else s.i_step%s.builds==0:
            s.update_timestep(); s.tick("dt"); u0=(s.P/(s.rho*s.gm1)-s.u).astype("f4"); s.tick("u0"); s.fbuild(u0); s.tick("build")
        s.update_residual(); s.tick("resid"); s.resid+=s.delta/(s.conf.cfl*s.dt_node); s.tick("add delta")
        s.frun(s.resid,s.dU); s.tick("solve"); ember.fortran.us_march(s.state,s.state0,s.dU,s.one,1.,s.conf.dampin,s.rfac); s.tick("march"); s.i_step+=1
        s.update_bconds(); s.apply_bconds(); s.tick("bconds"); s.fresh(); s.tick("filter")
class K2(K1):
    def advance(s):
        s.t0=time.perf_counter()
        if s.i_step==0: s.tt={}; s.fresh(); s.tick("filter")
        s.state0[:]=s.state; s.tick("copy")
        if s.i_step in s.builds if isinstance(s.builds,(tuple,set)) else s.i_step%s.builds==0:
            s.update_timestep(); s.tick("dt"); u0=(s.P/(s.rho*s.gm1)-s.u).astype("f4"); s.tick("u0"); s.fbuild(u0); s.tick("build")
        s.update_residual(); s.tick("resid")
        lib.step(C.byref(s.Fi),s.La1,len(s.L),p(s.resid),p(s.delta),p(s.dt_node),f(1/s.conf.cfl),p(s.r),f(s.Omega),p(s.fb),p(s.state),f(s.conf.dampin)); s.tick("solve"); s.i_step+=1
        s.update_bconds(); s.apply_bconds(); s.tick("bconds"); s.fresh(); s.tick("filter")
class K3(K2):
    """K2 with Anderson acceleration over the last `nh` steps, from step `i0`. The history is dropped if a step moves the flow over twice as far as the least so far in it."""
    nh=5; i0=25; cap=1e9; ndrop=0
    def fresh(s):
        if s.i_step>s.i0 and s.nh: s.mix()
        super().fresh()
    def mix(s):
        if not hasattr(s,"AW"): s.AW=np.ones((5,1),"f4")*np.ones(s.r.size,"f4"); s.AW[3]/=s.r; s.hX=[]; s.hF=[]; s.gam=[]; s.fn=[]
        U=s.state[:5]; X=s.state0[:5]; Fv=(U-X)*s.AW; Fv[:,s.i_set]=0; nf=float(np.sqrt(np.vdot(Fv,Fv)/s.r.size)); s.fn.append(nf); G=U.copy(order="F")
        if getattr(s,"lastF",None) is not None:
            s.hX.append(G-s.lastG); s.hF.append(Fv-s.lastF); s.hX=s.hX[-s.nh:]; s.hF=s.hF[-s.nh:]
        s.lastF,s.lastG=Fv,G
        if s.hF and nf>2*min(s.fn[-s.nh-1:]): s.hX=[]; s.hF=[]; s.ndrop+=1; return
        if s.hF:
            A=np.array([[np.vdot(a,b) for b in s.hF] for a in s.hF],"f8"); b=np.array([np.vdot(a,Fv) for a in s.hF],"f8"); d=np.sqrt(np.diag(A)); A/=d[:,None]*d; g=np.linalg.solve(A+1e-6*np.eye(len(d)),b/d)/d; s.gam.append(g)
            if abs(g).sum()>s.cap: g*=s.cap/abs(g).sum()
            for q,dx in zip(g,s.hX): U-=np.float32(q)*dx
            s.apply_bconds_wall()
    def apply_bconds_wall(s):
        if s.i_wall_node.size: ember.fortran.us_wall(s.state,s.r,s.Omega,s.i_wall_node,s.proj)
class K4(K2):
    """K2 with the flow at nodes `hold` kept at `kept`."""
    hold=None
    def fresh(s):
        if s.hold is not None: s.state[:,s.hold]=s.kept
        super().fresh()
from visc import Visc
class V:
    """Viscous terms for a march, held for the step; `set_visc` first"""
    vis=None; blocks=True; slope=2.; vevery=1; vstart=10
    def set_visc(s,*a): s.vis=Visc(s,*a); s.vis.setlinks(*s.block.i_node_node); s.tv=0.; s.nv=0
    def fresh(s):
        super().fresh(); t=time.perf_counter(); s.nv+=1
        if s.i_step<s.vstart or s.i_step%s.vevery==0: s.vis.force()
        s.tv+=time.perf_counter()-t
    def update_residual(s):
        super().update_residual()
        if s.vis: s.resid+=s.vis.F.T
class VK(V,K2):
    """Implicit; with `blocks` the viscous links and wall drag are in the matrix"""
    def viscous(s):
        if not s.blocks: return None,None
        s.kv=np.ascontiguousarray(s.vis.links(s.slope)[s.order]); s.wd=s.slope*s.vis.wd; return p(s.kv),p(s.wd)
class VD(V,D):
    """Explicit; the step is held to the limit of diffusion too"""
    def update_timestep(s):
        super().update_timestep()
        if s.vis: st=s.block.i_node_node[0]; k=np.add.reduceat(s.vis.links(),st[:-1])/s.rho; s.nlim=(2*k*s.dt_node>1).mean(); s.dt_node/=np.maximum(1,2*k*s.dt_node)
class VJ(V,J):
    """Implicit on stored blocks throughout, for trials of the cycle. No viscous links"""
class VA(VK,K3):
    """VK with Anderson acceleration"""
def cycle_kind(gam,gam1=0): C.c_int.in_dll(lib,"GAM").value=gam; C.c_int.in_dll(lib,"GAM1").value=gam1
