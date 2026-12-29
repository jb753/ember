import sys,os,time,types; S=os.path.dirname(os.path.abspath(__file__)); sys.argv=[sys.argv[0],"none"]+sys.argv[1:]
import ctypes as C, numpy as np
src=open(S+"/dres.py").read().split('if sys.argv[1]=="shift"')[0]; exec(src); from run_unstructured_duct import *; import ember.fortran
lib=C.CDLL(S+"/mgl.so"); ul=C.CDLL(os.path.dirname(os.path.abspath(__file__))+"/setup.so"); ln=C.c_long; ul.collapse.restype=ln; p=lambda x:x.ctypes.data_as(C.c_void_p); f=C.c_float; MODE="before"
class I(D):
    def setup(s,cfl,w,ns,al):
        s.icfl,s.w,s.ns,s.al=cfl,w,ns,al; b=s.block; n=s.r.size; A=s.kernels.residual_args; st,nb=b.i_node_node; s.st=np.ascontiguousarray(st,"i4"); s.nb=np.ascontiguousarray(nb,"i4")
        s.rev=np.empty(nb.size,"i4"); ul.reverse(ln(n),p(s.st),p(s.nb),p(np.empty(n,"i4")),p(s.rev)); s.Sf=np.empty((nb.size,4),"f4"); s.len=np.empty(nb.size,"f4"); ul.bothways(ln(n),p(s.st),p(s.nb),p(s.rev),p(A["s"]),p(s.r),p(s.Sf),p(s.len)); s.l=np.zeros(nb.size,"f4")
        c=A["i_corner"][0]; Sc=A["s_corner"]; s.cl=np.bincount(c,np.sqrt(Sc[0]**2+Sc[1]**2+(Sc[2]/s.r[c])**2),n)
        s.iw=np.full(n,-1,"i4"); s.iw[s.i_wall_node]=np.arange(s.i_wall_node.size); s.hide=np.zeros(n,"i4"); s.hide[s.i_set]=1
        s.dU,s.see,s.dq,s.low=(_alloc(8,n) for _ in range(4)); s.one=np.ones(n,"f4"); s.ts=0.; s.gm1=float(np.mean(s.fluid.get_gamma(s.rho,s.u)))-1
        if s.groups: s.groups.conf=types.SimpleNamespace(lag_mgrid=0.,cfl=1.)
    def advance(s):
        s.fresh(); s.state0[:]=s.state
        if s.i_step%5==0:
            s.update_timestep(); lib.speeds(s.r.size,p(s.st),p(s.nb),p(s.Sf),p(s.q),p(s.rho),p(s.a),p(s.len),p(s.l)); s.co=(s.cf*s.a*s.cl).astype("f4")
            if s.ef: s.Bi=np.zeros((s.r.size,25),"f4") if s.i_step==0 else s.Bi; u0=(s.P/(s.rho*s.gm1)-s.u).astype("f4"); lib.blocks(s.r.size,p(s.st),p(s.nb),p(s.Sf),p(s.co),p(s.q),p(s.rho),p(s.a),p(s.r),f(s.Omega),f(s.gm1),p(u0),p(s.dt_node),f(s.icfl),f(s.w),f(s.ef),p(s.Bi))
        s.i_step+=1
        for k,al in enumerate(s.al):
            if k: s.apply_bconds(); s.update_pressure()
            s.update_residual(); R=s.improve_residual(min(k,s.conf.n_stage-1)); u0=(s.P/(s.rho*s.gm1)-s.u).astype("f4"); t=time.perf_counter()
            if s.ef and s.ns==1: lib.sgsh(s.r.size,p(s.st),p(s.nb),p(s.Sf),p(s.q),p(s.rho),p(s.a),p(s.r),f(s.Omega),f(s.gm1),p(u0),f(s.w),f(s.ef),s.ns,p(R),p(s.iw),p(s.proj),p(s.hide),p(s.Bi),p(s.low),p(s.dU),p(s.see),p(s.dq)); s.ts+=time.perf_counter()-t
            elif s.ef: lib.sgsb(s.r.size,p(s.st),p(s.nb),p(s.Sf),p(s.q),p(s.rho),p(s.a),p(s.r),f(s.Omega),f(s.gm1),p(u0),f(s.w),f(s.ef),s.ns,p(R),p(s.iw),p(s.proj),p(s.hide),p(s.Bi),p(s.dU),p(s.see),p(s.dq)); s.ts+=time.perf_counter()-t
            else: lib.sgs(s.r.size,p(s.st),p(s.nb),p(s.Sf),p(s.l),p(s.co),p(s.q),p(s.rho),p(s.r),f(s.Omega),f(s.gm1),p(u0),p(s.dt_node),f(s.icfl),f(s.w),s.ns,p(R),p(s.iw),p(s.proj),p(s.hide),p(s.dU),p(s.see),p(s.dq)); s.ts+=time.perf_counter()-t
            ember.fortran.us_march(s.state,s.state0,s.dU,s.one,al,s.conf.dampin,s.rfac)
        s.update_bconds(); s.apply_bconds(); s.update_pressure()

class Lev(C.Structure): _fields_=[("n",C.c_int)]+[(k,C.c_void_p) for k in "st nb M D Di g x b r em".split()]
lib.rnorm.restype=C.c_double; DROP=-2147483648
def graph(a,b,w,n):
    k=a!=b; key=a[k].astype("i8")*n+b[k]; u,inv=np.unique(key,return_inverse=True); return np.r_[0,np.cumsum(np.bincount(u//n,minlength=n))].astype("i4"),(u%n).astype("i4"),np.bincount(inv,w[k]).astype("f4")
class J(I):
    """One stage a step, the equations solved by `nc` multigrid cycles (kind 'pair' or 'ember'), or by `nc` symmetric sweeps (kind None)."""
    near=None  # Rows of neighbours to group nodes by, if not those of the matrix
    def setmg(s,kind,nc,gam,om,nu,npair,th,nmin,cold):
        s.kind,s.nc,s.gam,s.om,s.nu=kind,nc,gam,om,nu; s.tb=s.tc=0.; s.lin=[]; n=s.r.size; st,nb=s.st,s.nb; s.keep=[]; s.L=[]; s.sizes=[]
        s.update_pressure(); s.update_timestep(); lib.speeds(n,p(st),p(nb),p(s.Sf),p(s.q),p(s.rho),p(s.a),p(s.len),p(s.l)); w=s.l.copy(); skip=s.hide
        while 1:
            a=dict(st=st,nb=nb,M=np.zeros(25*nb.size+8,"f4"),D=np.zeros(25*n+8,"f4"),Di=np.zeros(25*n+8,"f4"),x=_alloc(8,n),b=_alloc(8,n),r=_alloc(8,n)); s.sizes.append((n,nb.size)); done=kind is None or n<nmin
            if not done:
                if kind=="pair":
                    row=np.repeat(np.arange(n),np.diff(st)); g=np.arange(n); S1,N1,W1,m,sk=st,nb,w,n,skip
                    for _ in range(npair):
                        h=np.empty(m,"i4"); m2=lib.pairup(m,p(S1),p(N1),p(W1),f(th),None if sk is None else p(sk),p(h)); sk=None; g=np.where(g>=0,h[g],-1); G,B=g[row],g[nb]; ok=(G>=0)&(B>=0); S1,N1,W1=graph(G[ok],B[ok],w[ok],m2); m=m2
                else:
                    S1,N1=s.near if skip is not None and s.near else (st,nb)
                    if skip is not None: k=(np.repeat(skip,np.diff(S1))==0)&(skip[N1]==0); S1,N1=np.r_[0,np.cumsum(k)].astype("i4")[S1],N1[k]
                    h=np.empty(n,"i4"); ember.fortran.us_group(S1,N1,h)
                    if skip is not None: h=np.where(skip>0,-1,h)
                    used=np.zeros(n+1,"i4"); used[h]=1; used[-1]=0; g=np.where(h>=0,(np.cumsum(used)-1)[h],-1); m=int(used.sum())
                if m>.8*n: done=True
                else:
                    g=np.ascontiguousarray(g,"i4"); em=np.empty(nb.size,"i4"); S1=np.empty(m+1,"i4"); N1=np.empty(nb.size,"i4"); W1=np.empty(nb.size,"f4")
                    e=ul.collapse(ln(n),p(st),p(nb),p(w),p(g),ln(m),DROP,p(np.empty(m+1,"i4")),p(np.empty(n,"i4")),p(np.empty(m,"i4")),p(S1),p(N1),p(W1),p(em)); N1=N1[:e].copy(); W1=W1[:e].copy(); a.update(g=g,em=em)
            s.keep.append(a); s.L.append(Lev(n,*[C.c_void_p(a[k].ctypes.data) if k in a else None for k in "st nb M D Di g x b r em".split()]))
            if done: break
            st,nb,w,n,skip=S1,N1,W1,m,None
        s.La=(Lev*len(s.L))(*s.L)
    def solve(s,rep=False):
        L=s.La; N=len(s.L); h=[]
        if rep: s.keep[0]["x"][:]=0; h=[lib.rnorm(L)]
        if s.kind is None: lib.sgsM(L,s.nc)
        else:
            for k in range(s.nc):
                lib.cycle(L,N,s.gam,f(s.om),s.nu,int(k==0))
                if rep: h.append(lib.rnorm(L))
        return h
    def advance(s):
        s.fresh(); s.state0[:]=s.state; t=time.perf_counter()
        if s.i_step%s.every==0:
            s.update_timestep(); u0=(s.P/(s.rho*s.gm1)-s.u).astype("f4"); t=time.perf_counter()
            lib.assemble(C.byref(s.La,0),p(s.Sf),p(s.q),p(s.rho),p(s.a),p(s.r),f(s.Omega),f(s.gm1),p(u0),p(s.dt_node),f(s.icfl),f(s.w),f(s.ef),p(s.iw),p(s.proj),p(s.hide))
            for l in range(len(s.L)-1): lib.galerkin(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.La,(l+1)*C.sizeof(Lev)))
            s.tb+=time.perf_counter()-t
        s.update_residual(); R=s.improve_residual(0); s.keep[0]["b"][:]=R; lib.projR(s.r.size,p(s.iw),p(s.proj),p(s.r),f(s.Omega),p(s.keep[0]["b"]))
        if s.i_step in s.report: s.lin.append(s.solve(True))
        t=time.perf_counter(); s.solve(); s.tc+=time.perf_counter()-t
        s.dU[:]=s.keep[0]["x"]; s.dU[5:]=0; lib.projR(s.r.size,p(s.iw),p(s.proj),p(s.r),f(s.Omega),p(s.dU))
        ember.fortran.us_march(s.state,s.state0,s.dU,s.one,1.,s.conf.dampin,s.rfac); s.i_step+=1
        s.update_bconds(); s.apply_bconds(); s.update_pressure()
if __name__=="__main__":
    g=unstructured_duct(build_duct_grid(**eval(os.environ.get('GRID','dict(ncell=70000,nj=17,nk=17)'))),True)
    if os.environ.get("SHUF"):
        q=np.random.default_rng(9).permutation(g.n_node); place=np.argsort(q); N=g.nodes.copy(); N._data[:]=g.nodes._data[q]; bc=g.bconds
        g=UnstructuredBlock.from_cells(N,place[g.i_cell_node],{k:place[g.i_face[v]] for k,v in g.patch.items()}); g.bconds=bc
    for spec in sys.argv[2:]:
        kw=dict(kind='pair',nc=1,gam=1,om=1.,nu=1,npair=3,th=.25,nmin=60,every=5,rep=(4,14),ev=2,sig=.1,rf=.3,ex=0,cf=0.,ef=.05,dampin=25.,w=1.,ns=1,al=(1.,),nl=0,fac=.35,n=300,cfl=1000.); kw.update(eval("dict(%s)"%spec)); n=kw["n"]
        import dataclasses; g.bconds['i0']=dataclasses.replace(g.bconds['i0'],rf=kw['rf']); m=D(g,UnstructuredSolver(cfl=3.5,fac_mgrid=.35)) if kw['ex'] else J(g,UnstructuredSolver(cfl=1.,sf_resid=0.,dampin=kw["dampin"],n_levels=kw["nl"],fac_mgrid=kw["fac"])); m.ts=0.; m.tb=m.tc=0.; m.sizes=[(1,1)]; m.lin=[]; m.ef=kw['ef']; m.cf=kw['cf']; kw['ex'] or m.setup(kw["cfl"],kw["w"],kw["ns"],kw["al"]); H=[]; ok=1; m.every=kw['every']; m.report=kw['rep']; kw['ex'] or m.setmg(kw['kind'],kw['nc'],kw['gam'],kw['om'],kw['nu'],kw['npair'],kw['th'],kw['nmin'],0); T=0.; import nr; nr.fit(m,kw['sig'])
        for i in range(n):
            t0=time.perf_counter(); m.advance(); T+=time.perf_counter()-t0
            if i%kw["ev"]==0:
                if not m.P.min()>0: ok=0; break
                c=m.get_convergence(); H.append((i,c.mdot[1]/c.mdot[0]-1,c.s[1]-c.s[0],c.residual[4]))
        if not ok: print(spec,"| DIV at",i,flush=True); continue
        H=np.array(H); bad=np.flatnonzero((abs(H[:,1])>5e-4)|(abs(H[:,2]-3e-6)>1.2e-5)); k=bad[-1]+1; N=m.r.size; me=np.flatnonzero(abs(H[:,1])>5e-4)
        print(spec,"| settles",int(H[k,0]) if k<len(H)-1 else "NOT","mass by",int(H[me[-1]+1,0]) if me[-1]+1<len(H) else "NOT","| err",*["%+.1f"%(1e3*x) for x in H[::max(1,len(H)//12),1]],"| s end %.0e change %.0e | whole %.2f build %.2f per call solve %.2f us/node"%(H[-1,2],H[-1,3],1e6*T/n/N,1e6*m.tb/N/max(1,-(-n//m.every)),1e6*m.tc/n/N),"| levels",*[a for a,b in m.sizes],"blocks %.2f"%(sum(b for a,b in m.sizes)/m.sizes[0][1]),"| lin",*[" ".join("%.0e"%(v/h[0]) for v in h[1:]) for h in m.lin],flush=True)
