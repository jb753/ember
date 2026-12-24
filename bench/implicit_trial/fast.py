import sys,os; B=os.path.dirname(os.path.abspath(__file__))+"/"; O=B; sys.path[:0]=[B]
exec(open(B+"mgl.py").read().split("if __name__")[0].replace("os.path.dirname(os.path.abspath(__file__))","'"+B[:-1]+"'").replace('S+"/mgl.so"','O+os.environ.get("SO","fast")+".so"'))
class Fine(C.Structure): _fields_=[("n",C.c_int)]+[(k,C.c_void_p) for k in "st mid nb rev g emT iw hide proj E Di X p x b".split()]
def al1(n,t="f4"):
    b=np.zeros(n+16,t); o=-b.ctypes.data%64//b.itemsize; return b[o:o+n]
class K(J):
    """J with the fine level by `fast.c`."""
    def setfast(s):
        n=s.r.size; st,nb=s.st,s.nb; L0=s.keep[0]; row=np.repeat(np.arange(n),np.diff(st)); key=row.astype("i8")*n+nb; rev=np.searchsorted(key,nb.astype("i8")*n+row).astype("i4")
        low=nb<row; order=np.r_[np.flatnonzero(low),np.flatnonzero(~low)]; place=np.empty(nb.size,"i4"); place[order]=np.arange(nb.size); nl=int(low.sum())
        s1=np.r_[0,np.cumsum(np.bincount(row[low],minlength=n))].astype("i4"); mid=(nl+np.r_[0,np.cumsum(np.bincount(row[~low],minlength=n))]).astype("i4")
        E=al1(8*nb.size); E.reshape(-1,8)[:,1:4]=s.Sf[order,:3]; s.order=order
        s.fk=dict(st=s1,mid=mid,nb=nb[order],rev=place[rev[order]],g=L0["g"],emT=L0["em"][rev][order],iw=s.iw,hide=s.hide,proj=s.proj,E=E,Di=al1(40*n),X=al1(8*n),p=al1(8*n),x=al1(8*n)); s.fb=al1(8*n)
        s.Fi=Fine(n,*[C.c_void_p(s.fk[k].ctypes.data) if k in s.fk else None for k in "st mid nb rev g emT iw hide proj E Di X p x b".split()])
        s.La1=C.byref(s.La,C.sizeof(Lev)); assert s.proj.dtype==np.float32 and s.proj.flags.f_contiguous and s.proj.shape[:2]==(3,3)
    def fbuild(s,u0):
        lib.build(C.byref(s.Fi),s.La1,p(s.q),p(s.rho),p(s.a),p(s.r),f(s.Omega),f(s.gm1),p(u0),p(s.dt_node),f(s.icfl),f(s.w),f(s.ef))
        for l in range(1,len(s.L)-1): lib.galerkin(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.La,(l+1)*C.sizeof(Lev)))
    def frun(s,R,out): lib.run(C.byref(s.Fi),s.La1,len(s.L),p(R),p(s.r),f(s.Omega),p(s.fb),p(out))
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
