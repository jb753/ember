"""The implicit step on a Grid of hexahedra, in place: the flow stays in the blocks, whose own kernels give the residual, viscous terms, filter and boundary conditions.
Only the linear equations are on nodes merged at joins, by `gridin.c`. `Implicit(grid).run(n)`; `run_gridin.py` runs it with monitors."""
import os,sys,time,ctypes as C,numpy as np
import ember.grid,ember.fortran
from ember.grid import _SF2_MAX
from ember import _buffers
B=os.path.dirname(os.path.abspath(__file__)); lib=C.CDLL(B+"/"+os.environ.get("GRIDSO","gridkern.so")); ul=C.CDLL(B+"/setup.so"); lib.rows.restype=lib.targets.restype=lib.apart.restype=ul.collapse.restype=C.c_long
p=lambda a:None if a is None else a.ctypes.data_as(C.c_void_p); f=C.c_float; ln=C.c_long; ci=C.c_int
class Lev(C.Structure): _fields_=[("n",ci)]+[(k,C.c_void_p) for k in "st nb M D Di g x b r em".split()]
class G(C.Structure): _fields_=[("nc",ci),("N",ln),("h",C.c_void_p)]+[(k,C.c_void_p) for k in "c off kl S K slot g iw hide ts te tw cs cp proj st x b Di wd r".split()]+[("Om",f),("ef",f),("gm1",f),("unitA",f)]
class Half(C.Structure): _fields_=[(k,C.c_void_p) for k in "sl nl su nu Ml Mu".split()]+[("unit",f)]
CH=np.dtype([(k,"i4") for k in "reg m pl la lb ua ub off kl k flag up1 up2".split()]+[("e","i8"),("eu","i8")],align=True)
LN=np.dtype([("nb","i4"),("pl","i4"),("ax","i4",6),("S","f4",3),("d","i4")])
def al(shape,t="f4",fill=0):
    n=int(np.prod(shape)); b=np.empty(n*np.dtype(t).itemsize+128,"u1"); o=-b.ctypes.data%64; a=b[o:o+n*np.dtype(t).itemsize].view(t); a[:]=fill; return a.reshape(shape)
def merge(g):
    """Node of each place in the blocks, and the first place of each node, numbered as first met"""
    n0=np.cumsum([0]+[b.size for b in g]); lab=np.arange(n0[-1]); q=g.connectivity.periodic._get_communicator(); flat=lambda b,ijk:n0[b]+np.ravel_multi_index(tuple(ijk.T.astype(int)-1),g[b].shape,order="F")
    pr=[(flat(b,q.ijk_node_flat[b,i]),flat(c,q.ijk_node_flat[c,o])) for (b,i),((c,o),_) in q.pairs.items()]
    if pr:
        u,v=(np.concatenate(x) for x in zip(*pr))
        while 1:
            m=np.minimum(lab[u],lab[v]); old=lab.copy(); np.minimum.at(lab,u,m); np.minimum.at(lab,v,m)
            if (lab==old).all(): break
    first,ids=np.unique(lab,return_inverse=True);
    return ids.astype("i4"),first
def _by(a,on,sn,t,fill): o=al(sn.size,t,fill); o[on]=np.asarray(a)[sn[on]]; return o
def sides(b):
    """Each face of a block: nodes at the corners of its faces, the four behind them, its cells, and areas out of the block, all by place in the block"""
    I=np.arange(b.size).reshape(b.shape,order="F"); c=np.arange(b.vol_nd.size).reshape(b.vol_nd.shape,order="F")
    for ax,dA in enumerate((b.dAi_nd,b.dAj_nd,b.dAk_nd)):
        for e in (0,1):
            q=lambda n:np.stack([n[:-1,:-1],n[1:,:-1],n[1:,1:],n[:-1,1:]],-1).reshape(-1,4)
            yield "n"+"ijk"[ax] if e else "ijk"[ax]+"1",2*ax+e,q(np.take(I,-e,ax)),q(np.take(I,-2 if e else 1,ax)),np.take(c,-e,ax).ravel(),(2*e-1)*np.take(dA,-e,ax+1).reshape(3,-1).T
class Implicit:
    builds=(0,5)+tuple(range(20,20000,20)); slope=2.; vevery=3; vstart=5; dampin=25.; sf4=.005; sf2=1.; gam=2; gam1=1; bycell=False; tilt=True; s2max=_SF2_MAX
    def __init__(s,grid,cfl=1000.,sig=.3,ef=.05,viscous=True,group="cell",**kw):
        t0=time.perf_counter(); s.grid,s.cfl,s.viscous,s.i=grid,cfl,viscous,0; s.__dict__.update(kw); g=grid; s.tt={}; s.ids,s.first=merge(g); n=s.n=s.first.size; bs=list(g); np_=s.ids.size; N=s.N=(np_+64+1023)//1024*1024+80
        assert not any(b.i_cusp[0] for b in bs); Om=float(bs[0].Omega_nd); assert all(float(b.Omega_nd)==Om for b in bs)  # One frame, and no cusp
        for q in (*g.patches.inlet,*g.patches.outlet): q.sigma=sig
        n0=s.n0=np.cumsum([0]+[b.size for b in bs]); c0=np.cumsum([0]+[b.vol_nd.size for b in bs]); s.c0=c0; nc=s.ncell=int(c0[-1]); s.rp=al(N,fill=1); s.rp[:np_]=np.concatenate([np.asarray(b.r_nd).ravel(order="F") for b in bs]); r=s.rn=s.rp[s.first]
        two=lambda b:np.concatenate([b.dAi_nd[:,1:]+b.dAi_nd[:,:-1],b.dAj_nd[:,:,1:]+b.dAj_nd[:,:,:-1],b.dAk_nd[:,:,:,1:]+b.dAk_nd[:,:,:,:-1]]).reshape(9,-1,order="F").T
        BB=np.ascontiguousarray(np.concatenate([two(b) for b in bs]),"f4"); vol=np.concatenate([np.asarray(b.vol_nd).ravel(order="F") for b in bs]); s.g=((BB.reshape(-1,3,3)**2).sum(2)/(2*vol[:,None])).astype("f4")
        cpy=np.argsort(s.ids,kind="stable").astype("i4"); s.many=np.bincount(s.ids,minlength=n); cst=np.r_[0,np.cumsum(s.many)].astype("i8"); bl=np.repeat(np.arange(len(bs)),[b.size for b in bs]).astype("u2")
        e=lambda m:np.r_[1,np.full(m-2,2),1]; s.nround=np.bincount(s.ids,np.concatenate([(e(b.ni)[:,None,None]*e(b.nj)[:,None]*e(b.nk)).ravel(order="F") for b in bs]),n)  # Cells round each node
        # Walls: normals by side of the block, taken off in turn; wall cells for the drag
        N6=np.zeros((6,n,3)); wn=[]; A=[]
        for q,b in enumerate(bs):
            I=s.ids[n0[q]:n0[q+1]]; V=np.asarray(b.vol_nd).ravel(order="F")
            for name,side,on,off,cell,dA in sides(b):
                w=np.asarray(b.ijk_wall_conv["wall"+name]).squeeze().ravel()==0
                for c in on.T: np.add.at(N6[side],I[c[w]],dA[w])
                w=np.asarray(b.ijk_wall_visc["wall"+name]).squeeze().ravel()==0
                if w.any(): a=np.linalg.norm(dA[w],axis=1); wn.append(np.concatenate([I[on[w]],I[off[w]]],1)); A.append(np.stack([a,V[cell[w]]/a,np.asarray(b.Omega_wall_nd["omega_wall%s_nd"%name]).squeeze().ravel()[w]-Om],1))
        P=np.tile(np.eye(3),(n,1,1)); wall=np.zeros(n,bool)
        for m in N6:
            z=np.linalg.norm(m,axis=1); k=z>0; wall|=k; m[k]/=z[k,None]; m=np.einsum("nxy,ny->nx",P,m); z=np.linalg.norm(m,axis=1); k=z>.3; m=np.where(k[:,None],m/np.where(k,z,1)[:,None],0); P-=m[:,:,None]*m[:,None]
        wi=np.flatnonzero(wall&s.tilt); s.iwn=np.full(n,-1,"i4"); s.iwn[wi]=np.arange(wi.size); s.proj=np.ascontiguousarray(P[wi],"f4"); s.wi=wi.astype("i4")
        s.wn=np.ascontiguousarray(np.concatenate(wn),"i4") if wn and viscous else np.zeros((0,8),"i4"); s.A=np.ascontiguousarray(np.concatenate(A),"f4") if wn and viscous else np.zeros((0,3),"f4")
        ends=[s.ids[n0[q]+np.ravel_multi_index(tuple(e.get_ijk_node().reshape(-1,3).T),b.shape,order="F")] for q,b in enumerate(bs) for e in (*b.patches.inlet,*b.patches.outlet,*b.patches.mixing)]; e=np.unique(np.concatenate(ends)); s.hiden=np.zeros(n,"i4"); s.hiden[e]=1
        # Links, groups, and chunks
        shp=np.array([b.shape for b in bs],"i4"); n0,c0=n0.astype("i8"),c0.astype("i8"); st=np.empty(n+1,"i8"); a=(ln(n),p(s.ids),p(shp),p(n0),p(c0),p(BB),p(r),p(cst),p(cpy),p(bl),ln(nc),p(st)); e=lib.rows(*a,None); assert e>0,e; L=np.empty(e,LN); lib.rows(*a,p(L)); s.t1=time.perf_counter()-t0
        s.levels(st,L,group); g0=s.keep[0]["g"]
        # Chunks: stretches of a line off the joins, cut in eights, then nodes on joins
        q=np.flatnonzero(s.many[s.ids]==1); line=np.concatenate([np.arange(b.size)//b.ni+k for k,b in zip(n0,bs)]); new=np.r_[True,(np.diff(q)!=1)|(np.diff(line[q])!=0)]; at=np.arange(q.size); at-=np.maximum.accumulate(np.where(new,at,0)); ch=np.cumsum(at%8==0)-1; nreg=int(ch[-1])+1
        todo=np.flatnonzero(s.many>1).astype("i4"); sn=np.full(8*(nreg+todo.size+1),-1,"i4"); sn[8*ch+at%8]=s.ids[q]; odd=lib.apart(ln(todo.size),p(todo),p(st),p(L),C.c_void_p(sn.ctypes.data+32*nreg)); nc_=nreg+odd; sn=sn[:8*nc_].copy(); on=np.flatnonzero(sn>=0); lane=np.empty(n,"i4"); lane[sn[on]]=on; s.sn,s.lane=sn,lane
        rank=lane.copy(); k=lane<8*nreg; rank[k]=lane[k]//8*8+np.array([0,4,1,5,2,6,3,7])[lane[k]%8]; s.rank=rank; by=lambda a,t="f4",fill=0:_by(a,on,sn,t,fill)
        home=s.first.astype("i4"); ir2=(1/r**2).astype("f4"); out=np.zeros(5,"i8"); a=(ln(nc_),ln(nreg),p(sn),p(rank),p(home),p(st),p(L),p(s.slot0),ci(3*nc),p(s.iwn),p(s.hiden),p(ir2),p(out)); lib.pack(*a,*[None]*5); s.size=(nc_,nreg,*out)
        s.ch=np.empty(nc_,CH); s.S=al(32*out[0]); s.off=np.empty(out[1]+8,"i4"); s.kl=np.empty(out[2]+8,"i4"); s.K=al(8*out[3]); s.sl=np.empty(8*out[0],"u1"); lib.pack(*a,p(s.ch),p(s.S),p(s.off),p(s.kl),p(s.sl)); unit=1.
        if lib.half_areas(): a=s.S.reshape(-1,4,8); unit=float(a[:,3].max())/6e4; a[:,3]/=unit; h=al(s.S.size,"f2"); h[:]=s.S; s.S=h
        s.st_,s.L_=st,L
        m=np.where(sn[8*nreg:]>=0,s.many[sn[8*nreg:]],0); s.cs=np.r_[0,np.cumsum(m)].astype("i4"); s.cp=np.concatenate([cpy[cst[i]:cst[i+1]] for i in sn[8*nreg:] if i>=0]+[np.empty(0,"i4")]).astype("i4")
        s.seg=[]
        for q,b in enumerate(bs): I=lane[s.ids[n0[q]:n0[q+1]]]; at=np.arange(I.size); cut=np.flatnonzero((np.diff(I,prepend=-9)!=1)|(at%b.ni==0)); s.seg.append(np.r_[np.stack([cut,I[cut],np.diff(np.r_[cut,I.size])],1).ravel(),[-1,0,0]].astype("i4"))  # Stretches with places and lanes both in a row
        s.wl=lane[s.wn]; s.wn=home[s.wn]; s.iw=by(s.iwn,"i4",-1); s.hide=by(s.hiden,"i4"); s.gi=by(g0,"i4",-1); gp=g0[s.ids]; s.wp=s.iwn[s.ids]; s.ts=np.empty(8*nc_+1,"i4"); a=(ln(nc_),p(s.ch),p(s.off),p(s.sl),p(gp),p(s.wp),p(s.keep[1]["st"]),p(s.ts)); e=lib.targets(*a,None,None); s.te=np.empty(e+1,"i4"); s.tw=np.empty(e+1,"i4"); lib.targets(*a,p(s.te),p(s.tw)); s.r=by(r,fill=1); s.many=by(s.many,fill=1); s.nround=by(s.nround,fill=1)
        s.st=al(10*N,fill=1); s.x=al(7*N); s.b=al(5*8*nc_); s.Di=al(248*nc_); s.wd=al(8*nc_); s.dt=al(8*nc_,fill=1); s.wt=al(8*nc_); s.kc=al(3*nc+16) if viscous else None
        fl=bs[0].fluid; b=bs[0]; b.update_primitive(); s.gm1=float(np.mean(fl.get_gamma(b._rho_nd_uninit,b.u_nd)))-1; s.mu=float(fl._mu_nd)/b.L_ref if viscous else 0.
        s.G=G(nc_,N,C.addressof(s.half),*[p(x) for x in (s.ch,s.off,s.kl,s.S,s.K,s.sl,s.gi,s.iw,s.hide,s.ts,s.te,s.tw,s.cs,s.cp,s.proj,s.st,s.x,s.b,s.Di,s.wd,s.r)],Om,ef,s.gm1,unit); s.nb=ln(8*nc_); s.tmp=[np.empty(b.conserved_nd.shape,"f4",order="F") for b in bs]; s.a=[np.empty(b.shape,"f4",order="F") for b in bs]; s.Fr=[np.empty(b.vol_nd.shape,"f4",order="F") for b in bs]; s.tangent(); s.setup=time.perf_counter()-t0
    def levels(s,st,L,group):
        """Groups of nodes, by the package's grouping or by boxes of the blocks, down to under 60"""
        n=s.n; S=st.astype("i4"); nb=L["nb"].copy(); w=np.ones(nb.size,"f4"); hide=s.hiden; s.keep=[]; top=True
        while 1:
            a=dict(st=S,nb=nb);
            if not top: a.update(M=np.zeros(25*nb.size+8,"f4"),D=np.zeros(25*n+8,"f4"),Di=np.zeros(25*n+8,"f4"),x=al(8*n+8),b=al(8*n+8),r=al(8*n+8))
            s.keep.append(a)
            if n<60: break
            if top and isinstance(group,str) and group=="box":
                own=np.searchsorted(s.n0,s.first,"right")-1; h=np.empty(n,"i8")
                for q,b in enumerate(s.grid): k=own==q; ijk=np.stack(np.unravel_index(s.first[k]-s.n0[q],b.shape,order="F")); lo=ijk.min(1); ijk=(ijk-lo[:,None])//2; h[k]=(q<<48)+ijk[0]+(ijk[1]<<16)+(ijk[2]<<32)
                h=np.where(hide>0,-1,h); u,inv=np.unique(h,return_inverse=True); g=(inv-(u[0]<0)).astype("i4"); m=int(g.max())+1
            elif top and not isinstance(group,str): g=np.ascontiguousarray(group,"i4"); m=int(g.max())+1
            else:
                S1,N1=S,nb
                if top: k=(np.repeat(hide,np.diff(S))==0)&(hide[nb]==0); S1,N1=np.r_[0,np.cumsum(k)].astype("i4")[S],nb[k]
                h=np.empty(n,"i4"); ember.fortran.us_group(S1,N1,h); h=np.where(hide>0,-1,h) if top else h; used=np.zeros(n+1,"i4"); used[h]=1; used[-1]=0; g=np.where(h>=0,(np.cumsum(used)-1)[h],-1).astype("i4"); m=int(used.sum())
            if m>.8*n: break
            em=np.empty(nb.size,"i4"); S1=np.empty(m+1,"i4"); N1=np.empty(nb.size,"i4"); W1=np.empty(nb.size,"f4"); e=ul.collapse(ln(n),p(S),p(nb),p(w),p(g),ln(m),-2147483648,p(np.empty(m+1,"i4")),p(np.empty(n,"i4")),p(np.empty(m,"i4")),p(S1),p(N1),p(W1),p(em)); a.update(g=g,em=em)
            if top:
                rev=np.empty(nb.size,"i4"); ul.reverse(ln(n),p(S),p(nb),p(np.empty(n,"i4")),p(rev)); e2=em[rev]; k=e2>=0; s.slot0=np.full(nb.size,254,"u1"); s.slot0[e2==-2147483648]=255; q=e2[k]-S1[g[nb[k]]]; assert q.max()<254; s.slot0[k]=q; top=False
            S,nb,w,n=S1,N1[:e].copy(),W1[:e].copy(),m
        s.La=(Lev*(len(s.keep)-1))(*[Lev(len(a["st"])-1,*[p(a[k]) if k in a else None for k in "st nb M D Di g x b r em".split()]) for a in s.keep[1:]]); s.halves(); s.sizes=[len(a["st"])-1 for a in s.keep]
    def halves(s):
        """Room for the blocks of each coarse level to lower nodes and to upper"""
        o=[]; s.hv=[]
        for a in s.keep[1:]: n=len(a["st"])-1; row=np.repeat(np.arange(n),np.diff(a["st"])); w=a["nb"]<row; o.append([x for k in (w,~w) for x in (np.r_[0,np.cumsum(np.bincount(row[k],minlength=n))].astype("i4"),np.r_[a["nb"][k],np.zeros(8,"i4")].astype("i4"))]+[al(25*int(k.sum())+16,"u2") for k in (w,~w)])
        s.hv=o; s.half=(Half*len(o))(*[Half(*[p(x) for x in a],1.) for a in o])
    def tangent(s):
        """Take the flow through walls out of the first guess"""
        for q,b in enumerate(s.grid):
            I=s.ids[s.n0[q]:s.n0[q+1]]; k=np.flatnonzero(s.iwn[I]>=0); c=b.conserved_nd.reshape(-1,5,order="F"); m=c[k].copy(); r=s.rn[I[k]]; wt=s.G.Om*m[:,0]*r; v=np.stack([m[:,1],m[:,2],m[:,3]/r-wt],1); v=np.einsum("nxy,ny->nx",s.proj[s.iwn[I[k]]],v); c[k,1]=v[:,0]; c[k,2]=v[:,1]; c[k,3]=r*(v[:,2]+wt)
        s.grid.update_cached_conserved()
    def tick(s,k): t=time.perf_counter(); s.tt[k]=s.tt.get(k,0.)+t-s.t0; s.t0=t
    def residual(s,build):
        """Boundary conditions, then the residual at the nodes into `b`, with the dissipation in it"""
        g=s.grid; bs=list(g); g.update_cached_conserved(); g.update_bconds(cfl=1.); g.apply_bconds(); s.tick("bconds"); fresh=s.i<s.vstart or s.i%s.vevery==0
        if fresh or s.i==0:
            g.update_sources(not s.viscous)
            for b,q in zip(bs,s.Fr): q[:]=b.F_body_nd[...,2]
        else:
            for b,q in zip(bs,s.Fr):
                F=b.F_body_nd; F.flags.writeable=True; F[...,2]=q; F.flags.writeable=False
        s.tick("viscous")
        if build:
            g.update_timestep(rf=1.,add_sources=True); s.dt[s.sn>=0]=0. if s.bycell else 1e30
            for b,q in zip(bs,s.seg): (lib.mean if s.bycell else lib.least)(*b.shape,p(b.dt_vol_nd),p(q),p(s.dt))
            s.dt/=s.nround**(2 if s.bycell else 1); s.wr=(1/(s.dt*s.nround)).astype("f4"); s.wt[:]=1/(s.dt*s.many)
        else: g.add_polar_source()
        s.tick("dt, polar"); g.update_residual(sf=0.); s.tick("resid"); s.b[:]=0
        for b,t in zip(bs,s.tmp):
            _buffers.par_copy(t,b.conserved_nd); sf2n,dx=_buffers.carve_view(b.scratch,(*b.shape,3),b.shape); ember.fortran.smooth3d_adaptive(x=t,p=b.P_nd,t=b.T_nd,sf4=s.sf4,sf2p=s.sf2,sf2t=s.sf2,sf2n=sf2n,dx=dx,s2max=s.s2max)
        s.tick("filter")
        for b,t,q in zip(bs,s.tmp,s.seg): lib.rhs(*b.shape,p(b.residual_nd),p(b.dt_vol_nd) if s.bycell else None,p(s.wr),p(t),p(b.conserved_nd),p(s.wt),p(q),s.nb,p(s.b))
        s.tick("to nodes")
    def matrix(s):
        for q,(b,a) in enumerate(zip(s.grid,s.a)):
            b.fluid.get_a(b._rho_nd_uninit,b.u_nd,out=a); lib.state(ln(b.size),p(b.conserved_nd),p(b.P_nd),p(b.u_nd),p(a),p(b.r_nd),f(s.gm1),ln(s.N),C.c_void_p(s.st.ctypes.data+4*int(s.n0[q])))
            if s.viscous: mt=b._get_data_by_keys(("mu_turb",),raise_uninit=False); lib.strength(*b.shape,C.c_void_p(s.g.ctypes.data+12*int(s.c0[q])),p(mt),f(s.mu),f(s.slope),ln(s.ncell),C.c_void_p(s.kc.ctypes.data+4*int(s.c0[q])))
        s.wd[:]=0; lib.drag(ln(len(s.wn)),p(s.wn),p(s.wl),p(s.A),p(s.st),p(s.rp),ln(s.N),f(s.G.Om),f(s.mu),f(s.slope),p(s.wd)); lib.build(C.byref(s.G),s.La,p(s.dt),f(s.cfl),p(s.kc),p(s.rp),p(s.wp))
        for l in range(len(s.La)-1): lib.galerkin(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.La,(l+1)*C.sizeof(Lev)))
        for l in range(len(s.La)): lib.halve(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.half,l*C.sizeof(Half)))
    def advance(s):
        s.t0=time.perf_counter(); build=s.i in s.builds; s.residual(build)
        if build: s.matrix(); s.tick("build")
        C.c_int.in_dll(lib,"GAM").value=s.gam; C.c_int.in_dll(lib,"GAM1").value=s.gam1; lib.step(C.byref(s.G),s.La,ci(len(s.keep)),ln(s.n),f(s.dampin)); s.tick("solve")
        for b,q in zip(s.grid,s.seg): lib.add(*b.shape,p(s.b),p(q),s.nb,p(b.conserved_nd))
        s.tick("add"); s.i+=1
    def run(s,n):
        for _ in range(n): s.advance()
        s.grid.update_cached_conserved(); s.grid.apply_bconds(); return s.grid
