"""The implicit step on a Grid of hexahedra, in place: the flow stays in the blocks, whose own kernels give the residual, viscous terms, filter and boundary conditions.
Only the linear equations are on nodes merged at joins, by `gridin.c`. `Implicit(grid).run(n)`; `run_gridin.py` runs it with monitors."""
import os,sys,time,ctypes as C,numpy as np
import ember.grid,ember.fortran
from ember.grid import _SF2_MAX
B=os.path.dirname(os.path.abspath(__file__)); lib=C.CDLL(B+"/"+os.environ.get("GRIDSO","gridkern.so")); ul=C.CDLL(B+"/setup.so"); lib.collect.restype=C.c_long
for _k in "merge face project rows number lines apart stretches targets compact places".split(): getattr(lib,_k).restype=C.c_long
p=lambda a:None if a is None else a.ctypes.data_as(C.c_void_p); f=C.c_float; ln=C.c_long; ci=C.c_int
class Lev(C.Structure): _fields_=[("n",ci)]+[(k,C.c_void_p) for k in "st nb M D Di g x b r em".split()]
class G(C.Structure): _fields_=[("nc",ci),("N",ln),("h",C.c_void_p)]+[(k,C.c_void_p) for k in "c off kl S K slot g iw hide ts te tw cs cp proj st x b Di wd r Om".split()]+[("ef",f),("gm1",f),("unitA",f),("wc",f),("ws",f)]+[(k,ci) for k in "nu njc nrt ntn".split()]+[(k,C.c_void_p) for k in "ul ls uf jc sec ro rp jo jp cc ncc prog".split()]+[("ep",ln)]+[(k,C.c_void_p) for k in ("jid","jpl","cpl","cid")]+[("nj",ln),("joff",ln),("ncpl",ln)]+[(k,C.c_void_p) for k in ("xj","sj")]
class Half(C.Structure): _fields_=[(k,C.c_void_p) for k in "sl nl su nu Ml Mu".split()]+[("unit",f)]
CH=np.dtype([(k,"i4") for k in "reg m pl la lb ua ub off kl k flag up1 up2".split()]+[("e","i8"),("eu","i8")],align=True)
BL=np.dtype([("ni","i4"),("nj","i4"),("nk","i4"),("n0","i8")]+[(k,"u8") for k in "U P T R dt seg sp".split()],align=True); at=lambda a:a.__array_interface__["data"][0]
LN=np.dtype([("pl","i4"),("at","i4"),("S","f4",3)])
def al(shape,t="f4",fill=0):
    n=int(np.prod(shape)); b=np.empty(n*np.dtype(t).itemsize+128,"u1"); o=-b.ctypes.data%64; a=b[o:o+n*np.dtype(t).itemsize].view(t); fill is None or a.fill(fill); return a.reshape(shape)
def cusp(b):
    """The nodes along a cusp, whose two sides are one node here: x, r and the flow are the same on both. But not its first, where the trailing edge is still thick and each side is on a wall of its own"""
    return slice(b.i_cusp[0],b.i_cusp[1]),slice(b.j_cusp[0]-1,b.j_cusp[1])
def merge(g):
    """Node of each place in the blocks, numbered as first met, the first place of each node, how many it has, and all of them"""
    n0=np.cumsum([0]+[b.size for b in g]); q=g.connectivity.periodic._get_communicator(); flat=lambda b,ijk:n0[b]+np.ravel_multi_index(tuple(ijk.T.astype(int)-1),g[b].shape,order="F")
    pr=[(flat(b,q.ijk_node_flat[b,i]),flat(c,q.ijk_node_flat[c,o])) for (b,i),((c,o),_) in q.pairs.items()] if q is not None else []
    for q,b in enumerate(g):
        if b.i_cusp[0]: k=(n0[q]+np.arange(b.size)).reshape(b.shape,order="F")[cusp(b)]; pr.append((k[...,0].ravel(),k[...,-1].ravel()))
    u,v=(np.concatenate([np.empty(0,"i4"),*x]).astype("i4") for x in (zip(*pr) if pr else ((),())))
    m=int(n0[-1]); ids,first,many,cpy=(np.empty(m,"i4") for _ in range(4)); cst=np.empty(m+1,"i8"); n=lib.merge(ln(m),ln(u.size),p(u),p(v),p(ids),p(first),p(many),p(cst),p(cpy)); return ids,first[:n].copy(),many[:n].copy(),cst[:n+1].copy(),cpy
def _by(a,on,sn,t,fill): o=al(sn.size,t,fill); o[on]=np.asarray(a)[sn[on]]; return o
class Implicit:
    builds=(0,5,20)+tuple(range(40,20000,40)); slope=2.; vevery=3; vstart=5; refevery=8; dampin=25.; sf4=.005; sf2=1.; gam=2; gam1=1; bycell=False; tilt=True; s2max=_SF2_MAX; keep_links=False; by_colour=True
    def __init__(s,grid,cfl=1000.,sig=.3,rf=.6,ef=.05,wc=1.,ws=1.,viscous=True,group="cell",sfd=.0125,sfdmax=.05,sfdw=30.,sfdat=40,ramp=None,**kw):
        """ramp=(c,n): CFL from c up to `cfl` in equal ratios over n steps, for a poor first guess, with the matrix built every 4 steps on the way.
        sfd: gain a step for each tenfold fall in the change per step after step `sfdat`, up to `sfdmax`; the mean is over `sfdw` steps. 0 for none"""
        t0=time.perf_counter(); s.grid,s.cfl,s.viscous,s.i,s.ramp=grid,cfl,viscous,0,ramp; s.__dict__.update(kw); s.sfd,s.sfdmax,s.sfdw,s.sfdat,s.gain,s.fall=sfd,sfdmax,sfdw,sfdat,0.,None; s.mean=[np.empty_like(b.conserved_nd) for b in grid] if sfd else []; g=grid; s.tt={}; s.ids,s.first,s.many,cst,cpy=merge(g); n=s.n=s.first.size; bs=list(g); np_=s.ids.size; N=s.N=(np_+64+1023)//1024*1024+80
        for b in bs:
            if b.i_cusp[0]: c=b.conserved_nd[cusp(b)]; m=.5*(c[:,:,0]+c[:,:,-1]); c[:,:,0]=m; c[:,:,-1]=m
        s.Om=[float(b.Omega_nd) for b in bs]; s.ends=[(x,k=="outlet") for b in bs for k in ("inlet","mixing","outlet") for x in getattr(b.patches,k)]
        for q in (*g.patches.inlet,*g.patches.outlet,*g.patches.mixing): q.sigma=sig
        for q in g.patches.mixing: q.rf_exchange=rf
        n0=s.n0=np.cumsum([0]+[b.size for b in bs]); c0=np.cumsum([0]+[b.vol_nd.size for b in bs]); s.c0=c0; nc=s.ncell=int(c0[-1]); s.rp=al(N,fill=1); s.rp[:np_]=np.concatenate([np.asarray(b.r_nd).ravel(order="F") for b in bs]); r=s.rn=s.rp[s.first]; ir2=(1/r**2).astype("f4"); shp=np.array([b.shape for b in bs],"i4"); fa=lambda x:p(np.asfortranarray(x,"f4"))
        # Areas across cells, and walls: normals by side of the block, taken off in turn; wall cells for the drag
        BB=np.empty((nc+1,9),"f4"); s.g=np.empty((nc,3),"f4"); s.nround=np.zeros(n,"i4"); most=sum(2*(i*j+j*k+k*i) for i,j,k in (shp-1).tolist()); N6=np.zeros((min(n,4*most),18)); s.iwn=np.full(n,-1,"i4"); s.wn=np.empty((most,8),"i4"); s.A=np.empty((most,4),"f4"); nw=ln(0); e=0; one=np.ones(int(((shp-1).prod(1)).max()) if n else 1,"f4")
        for q,b in enumerate(bs):
            I=C.c_void_p(s.ids.ctypes.data+4*int(n0[q])); lib.cells(p(shp[q]),fa(b.dAi_nd),fa(b.dAj_nd),fa(b.dAk_nd),fa(b.vol_nd),I,p(BB[c0[q]:]),p(s.g[c0[q]:]),p(s.nround))
            for side,name in enumerate(("i1","ni","j1","nj","k1","nk")): e=lib.face(p(shp[q]),side,fa((b.dAi_nd,b.dAj_nd,b.dAk_nd)[side//2]),fa(b.vol_nd),I,fa(b.ijk_wall_conv["wall"+name]),fa(b.ijk_wall_visc["wall"+name]) if viscous else p(one),fa(b.Omega_wall_nd["omega_wall%s_nd"%name]),f(s.Om[q]),p(s.iwn),C.byref(nw),p(N6),ln(e),p(s.wn),p(s.A))
        s.wn=s.wn[:e].copy(); s.A=s.A[:e].copy(); s.wi=np.empty(nw.value,"i4"); s.proj=np.empty((nw.value,9),"f4"); k=lib.project(ln(n),int(s.tilt),p(N6),p(s.iwn),p(s.wi),p(s.proj)); s.wi=s.wi[:k]; s.proj=s.proj[:k].reshape(-1,3,3)
        ends=[s.ids[n0[q]+np.ravel_multi_index(tuple(e.get_ijk_node().reshape(-1,3).T),b.shape,order="F")] for q,b in enumerate(bs) for e in (*b.patches.inlet,*b.patches.outlet,*b.patches.mixing)]; e=np.unique(np.concatenate(ends)); s.hiden=np.zeros(n,"i4"); s.hiden[e]=1
        # Links, groups, and chunks
        n0,c0=n0.astype("i8"),c0.astype("i8"); room=26*n+38*int((s.many>1).sum()); L=np.empty(room,LN); nb=np.empty(room,"i4"); ax=np.empty((room,6),"i4"); st=np.empty(n+1,"i4"); top=f(); along=ln(); bl=np.repeat(np.arange(len(bs)),[b.size for b in bs]).astype("u2")
        e=lib.rows(ln(n),p(s.ids),p(shp),p(n0),p(c0),p(BB),p(r),p(ir2),p(cst),p(cpy),p(bl),ln(nc),p(st),p(L),p(nb),p(ax),C.byref(along),C.byref(top)); assert e>0,e; L=L[:e]; nb=nb[:e].copy(); s.t1=time.perf_counter()-t0
        s.levels(st,nb,group); g0=s.keep[0]["g"]
        # Chunks: stretches of a line off the joins, cut in eights, then nodes on joins
        sn=np.empty(8*(np_+1),"i4"); s.ls=np.empty(int((shp[:,1]*shp[:,2]).sum())+1,"i4"); nreg=lib.lines(ln(len(bs)),p(shp),p(s.ids),p(s.many),p(sn),p(s.ls)); c=np.empty(n,"i4"); k=lib.colour(ln(n),p(st),p(nb),p((s.many>1).astype("u1")),p(c)); assert k>=0; s.jc=np.empty(k+1,"i4"); nc_=nreg+lib.apart(ln(n),k,p(c),C.c_void_p(sn.ctypes.data+32*nreg),p(s.jc)); s.jc+=nreg; sn=sn[:8*nc_].copy(); on=np.flatnonzero(sn>=0); lane=np.empty(n,"i4"); lane[sn[on]]=on; s.sn,s.lane=sn,lane
        rank=lane.copy(); k=lane<8*nreg; rank[k]=lane[k]//8*8+np.array([0,4,1,5,2,6,3,7])[lane[k]%8]; s.rank=rank; by=lambda a,t="f4",fill=0:_by(a,on,sn,t,fill)
        home=s.first; unit=top.value/6e4 if lib.half_areas() else 1.; out=np.zeros(5,"i8"); col=np.empty(e,"u1"); s.ch=np.empty(nc_,CH); a=(ln(nc_),ln(nreg),p(sn),p(rank),p(home),p(st),p(nb),p(L),p(ax),p(s.slot0),ci(3*nc),p(s.iwn),p(s.hiden),p(ir2),f(unit),p(col),p(s.ch),p(out)); lib.pack(*a,*[None]*4); s.size=(nc_,nreg,*out.tolist())
        s.S=al(32*int(out[0]),"f2" if lib.half_areas() else "f4",None); s.off=np.empty(out[1]+8,"i4"); s.kl=np.empty(out[2]+8,"i4"); s.K=al(8*out[3]); s.sl=np.empty(8*out[0],"u1"); lib.pack(*a,p(s.S),p(s.off),p(s.kl),p(s.sl))
        if s.keep_links: s.st_,s.L_=st,dict(nb=nb,pl=L["pl"],S=L["S"],ax=np.where(L["at"][:,None]>=0,ax[L["at"]],-1),d=(L["at"]>=0).astype("i4"))
        k=sn[8*nreg:]; s.cs=np.empty(k.size+1,"i4"); s.cp=np.empty(int(s.many[k[k>=0]].sum()),"i4"); lib.copies(ln(k.size),p(k),p(cst),p(cpy),p(s.cs),p(s.cp))
        s.seg=[]; t=np.empty(3*(int(shp.prod(1).max())+1),"i4")  # Stretches with places and lanes both in a row
        for q,b in enumerate(bs): k=lib.stretches(ln(b.size),b.ni,p(s.ids[n0[q]:]),p(lane),p(t)); s.seg.append(t[:3*k+3].copy())
        s.wl=lane[s.wn]; s.wn=home[s.wn]; s.iw=by(s.iwn,"i4",-1); s.hide=by(s.hiden,"i4"); s.gi=by(g0,"i4",-1); gp=g0[s.ids]; s.wp=s.iwn[s.ids]; s.ts=np.empty(8*nc_+1,"i4"); te,tw=(np.empty(40*n,"i4") for _ in "ab"); e=lib.targets(ln(nc_),p(s.ch),p(s.off),p(s.sl),p(gp),p(s.wp),p(s.keep[1]["st"]),p(s.ts),p(te),p(tw)); s.te=te[:e+1].copy(); s.tw=tw[:e+1].copy(); s.r=by(r,fill=1); w=np.empty(n,"f4"); w[s.ids]=np.repeat(np.array(s.Om,"f4"),[b.size for b in bs]); s.om=by(w); s.many=by(s.many,fill=1); s.nround=by(s.nround,fill=1)
        s.ul=np.concatenate([[0],np.cumsum(np.repeat(shp[:,1],shp[:,2]))]).astype("i4"); s.uf=np.concatenate([np.arange(k)==0 for k in shp[:,2]]).astype("i4"); s.prog=np.zeros(16*s.uf.size+16,"i8"); s.sec,s.runo,s.runp=(np.empty(257,"i4") for _ in range(3)); ng=ln(s.sizes[1]); s.nrt=lib.runs(ln(nreg),256,ng,p(s.gi),p(s.sec),p(s.runo),p(s.runp)); assert s.nrt>0; k=C.c_void_p(s.gi.ctypes.data+32*nreg); s.jo=np.empty(nc_-nreg+1,"i4"); s.jp=np.empty(129,"i4"); s.ntn=lib.turns(ln(nc_-nreg),ng,k,p(s.jo),p(s.jp)); assert s.ntn>=0
        s.sp=[np.searchsorted(t[:-3:3],np.arange(b.nk+1)*b.ni*b.nj).astype("i4") for b,t in zip(bs,s.seg)]; s.nreg8=ln(8*nreg)
        s.Bl=np.zeros(len(bs),BL); assert min(min(b.shape) for b in bs)>=5  # Blocks, and their planes from the largest down
        for q,b in enumerate(bs): d=s.Bl[q]; d["ni"],d["nj"],d["nk"]=b.shape; d["n0"]=s.n0[q]; d["seg"]=at(s.seg[q]); d["sp"]=at(s.sp[q])
        s.pl=np.array([(q,k) for q in np.argsort([-b.ni*b.nj for b in bs],kind="stable") for k in range(bs[q].nk)],"i4"); s.most=(5*max(b.ni*b.nj for b in bs)+127)//64*64; s.tmp=al(s.most*lib.threads(),fill=None)
        # What the join chunks read, packed by node
        nq=nc_-nreg; s.joff=int(s.ch["off"][nreg]) if nq else 0; k=int(out[1])-s.joff if nq else 0; s.jid=np.empty(k+8,"i4"); s.jpl=np.empty(8*nq+min(k,n)+8,"i4"); s.nj=lib.compact(ln(nq),p(s.ch[nreg:]),ln(k),C.c_void_p(s.off.ctypes.data+4*s.joff),p(s.ids),ln(n),p(np.empty(n,"i4")),p(s.jid),p(s.jpl)); s.jpl=s.jpl[:s.nj+8].copy(); s.xj=al(8*s.nj+64); s.sj=al(8*s.nj+64); s.cpl,s.cid=(np.empty(s.cp.size+1,"i4") for _ in "ab"); s.ncpl=lib.places(ln(8*nq),p(s.cs),p(s.cp),ln(N),p(np.empty(N,"i4")),p(s.cpl),p(s.cid))
        s.st=al(10*N,fill=1); s.x=al(7*N); s.b=al(5*8*nc_); s.Di=al(248*nc_); s.wd=al(8*nc_); s.dt=al(8*nc_,fill=1); s.wt=al(8*nc_); s.kc=al(3*nc+16) if viscous else None
        fl=bs[0].fluid; b=bs[0]; b.update_primitive(); s.gm1=float(np.mean(fl.get_gamma(b._rho_nd_uninit,b.u_nd)))-1; s.mu=float(fl._mu_nd)/b.L_ref if viscous else 0.
        s.G=G(nc_,N,C.addressof(s.half),*[p(x) for x in (s.ch,s.off,s.kl,s.S,s.K,s.sl,s.gi,s.iw,s.hide,s.ts,s.te,s.tw,s.cs,s.cp,s.proj,s.st,s.x,s.b,s.Di,s.wd,s.r,s.om)],ef,s.gm1,unit,wc,ws,s.uf.size,s.jc.size-1,s.nrt,s.ntn,*[p(x) for x in (s.ul,s.ls,s.uf,s.jc,s.sec,s.runo,s.runp,s.jo,s.jp)],C.addressof(s.cc),p(s.ncc),p(s.prog),0,p(s.jid),p(s.jpl),p(s.cpl),p(s.cid),s.nj,s.joff,s.ncpl,p(s.xj),p(s.sj)); s.nb=ln(8*nc_); s.a=[np.empty(b.shape,"f4",order="F") for b in bs]; s.Fr=[np.empty(b.vol_nd.shape,"f4",order="F") for b in bs]; s.tangent(); s.setup=time.perf_counter()-t0
    def levels(s,st,nb,group):
        """Groups of nodes, by the package's grouping or by boxes of the blocks, down to under 60"""
        n=s.n; S=st; w=np.ones(nb.size,"f4"); hide=s.hiden; s.keep=[]; top=True; s.cols=[]; P=pf=None; S_,nb_=st,nb
        while 1:
            a=dict(st=S_,nb=nb_);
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
                if top: S1,N1=np.empty(n+1,"i4"),np.empty(nb.size+1,"i4"); lib.open_links(ln(n),p(S),p(nb),p(hide),p(S1),p(N1)); N1=N1[:S1[-1]]
                g=np.empty(n,"i4"); ember.fortran.us_group(S1,N1,g); m=lib.number(ln(n),p(hide) if top else None,p(g))
            if m>.8*n: break
            em=np.empty(nb.size,"i4"); S1=np.empty(m+1,"i4"); N1=np.empty(nb.size,"i4"); W1=np.empty(nb.size,"f4"); e=lib.collect(ln(n),p(S),p(nb),p(w),p(g),ln(m),-2147483648,p(np.empty(m+1,"i4")),p(np.empty(n,"i4")),p(np.empty(m,"i4")),p(S1),p(N1),p(W1),p(em)); N1=N1[:e].copy()
            c=np.zeros(m,"i4"); k=lib.colour(ln(m),p(S1),p(N1),None,p(c)) if m>4000 and s.by_colour else 0; assert k>=0; Q=np.argsort(c,kind="stable").astype("i4"); P1=np.empty(m,"i4"); P1[Q]=np.arange(m,dtype="i4"); s.cols.append(np.concatenate([[0],np.cumsum(np.bincount(c,minlength=k))]).astype("i4") if k else np.zeros(1,"i4"))
            S2,N2,pm,em2=np.empty(m+1,"i4"),np.empty(e,"i4"),np.empty(e,"i4"),np.empty(nb.size,"i4"); lib.relabel(ln(m),p(S1),p(N1),p(P1),p(Q),p(S2),p(N2),p(pm)); lib.remap(ln(nb.size),p(em),p(pf),p(pm),p(P1),p(em2)); g2=np.where(g>=0,P1[g],-1).astype("i4")
            if P is not None: h=np.empty(n,"i4"); h[P]=g2; g2=h
            a.update(g=g2,em=em2)
            if top: top=False; rev=np.empty(e,"i4"); ul.reverse(ln(m),p(S2),p(N2),p(np.empty(m,"i4")),p(rev)); s.slot0=np.empty(nb.size,"u1"); y=lib.wayback(ln(nb.size),p(em2),ln(e),p(S2),p(N2),p(rev),p(s.slot0)); assert y<254
            S,nb,w,n,P,pf,S_,nb_=S1,N1,W1[:e].copy(),m,P1,pm,S2,N2
        s.ncc=np.array([x.size-1 for x in s.cols]+[0],"i4"); s.cc=(C.c_void_p*(len(s.cols)+1))(*[x.ctypes.data for x in s.cols],None)
        s.La=(Lev*(len(s.keep)-1))(*[Lev(len(a["st"])-1,*[p(a[k]) if k in a else None for k in "st nb M D Di g x b r em".split()]) for a in s.keep[1:]]); s.halves(); s.sizes=[len(a["st"])-1 for a in s.keep]
    def halves(s):
        """Room for the blocks of each coarse level to lower nodes and to upper"""
        s.hv=[]
        for a in s.keep[1:]: n=len(a["st"])-1; sl,su=np.empty(n+1,"i4"),np.empty(n+1,"i4"); nl,nu=(np.zeros(a["nb"].size+8,"i4") for _ in "ab"); lib.split(ln(n),p(a["st"]),p(a["nb"]),p(sl),p(nl),p(su),p(nu)); s.hv.append([sl,nl[:sl[-1]+8].copy(),su,nu[:su[-1]+8].copy(),al(25*int(sl[-1])+16,"u2"),al(25*int(su[-1])+16,"u2")])
        s.half=(Half*len(s.hv))(*[Half(*[p(x) for x in a],1.) for a in s.hv])
    def tangent(s):
        """Take the flow through walls out of the first guess"""
        for q,b in enumerate(s.grid):
            I=s.ids[s.n0[q]:s.n0[q+1]]; k=np.flatnonzero(s.iwn[I]>=0); c=b.conserved_nd.reshape(-1,5,order="F"); m=c[k].copy(); r=s.rn[I[k]]; wt=s.Om[q]*m[:,0]*r; v=np.stack([m[:,1],m[:,2],m[:,3]/r-wt],1); v=np.einsum("nxy,ny->nx",s.proj[s.iwn[I[k]]],v); c[k,1]=v[:,0]; c[k,2]=v[:,1]; c[k,3]=r*(v[:,2]+wt)
        s.grid.update_cached_conserved()
    def tick(s,k): t=time.perf_counter(); s.tt[k]=s.tt.get(k,0.)+t-s.t0; s.t0=t
    def bconds(s):
        """`update_bconds` of the grid, but with the mean flow that each condition is linear about taken every `refevery` steps after the first few, as it moves slowly"""
        fresh=s.i<s.vstart or s.i%s.refevery==0; s.grid.connectivity.mixing.exchange()
        for q,out in s.ends:
            if fresh: q.update_soln()
            if out: q.update_target(1.)
            q.advance()
    def residual(s,build):
        """Boundary conditions, then the residual at the nodes into `b`, with the dissipation in it"""
        g=s.grid; bs=list(g); g.update_cached_conserved(); s.bconds(); g.apply_bconds(); s.tick("bconds"); fresh=s.i<s.vstart or s.i%s.vevery==0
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
        s.tick("dt, polar"); g.update_residual(sf=0.); s.tick("resid")
        for q,b in enumerate(bs): d=s.Bl[q]; d["U"],d["P"],d["T"],d["R"]=(at(x) for x in (b.conserved_nd,b.P_nd,b.T_nd,b.residual_nd)); d["dt"]=at(b.dt_vol_nd) if s.bycell else 0
        lib.rhs(p(s.Bl),p(s.pl),ln(len(s.pl)),p(s.tmp),ln(s.most),f(s.sf4),f(s.sf2),f(s.s2max),p(s.wr),p(s.wt),s.nb,s.nreg8,p(s.b),p(s.x),ln(s.N))
        lib.gather(C.byref(s.G),p(s.x))
        s.tick("to nodes")
    def matrix(s):
        for q,(b,a) in enumerate(zip(s.grid,s.a)):
            b.fluid.get_a(b._rho_nd_uninit,b.u_nd,out=a); lib.state(ln(b.size),p(b.conserved_nd),p(b.P_nd),p(b.u_nd),p(a),p(b.r_nd),f(s.gm1),ln(s.N),C.c_void_p(s.st.ctypes.data+4*int(s.n0[q])))
            if s.viscous: mt=b._get_data_by_keys(("mu_turb",),raise_uninit=False); lib.strength(*b.shape,C.c_void_p(s.g.ctypes.data+12*int(s.c0[q])),p(mt),f(s.mu),f(s.slope),ln(s.ncell),C.c_void_p(s.kc.ctypes.data+4*int(s.c0[q])))
        s.wd[:]=0; lib.drag(ln(len(s.wn)),p(s.wn),p(s.wl),p(s.A),p(s.st),p(s.rp),ln(s.N),f(s.mu),f(s.slope),p(s.wd)); lib.build(C.byref(s.G),s.La,p(s.dt),f(s.now),p(s.kc),p(s.rp),p(s.wp))
        for l in range(len(s.La)-1): lib.coarser(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.La,(l+1)*C.sizeof(Lev)))
        for l in range(len(s.La)): lib.halve(C.byref(s.La,l*C.sizeof(Lev)),C.byref(s.half,l*C.sizeof(Half)))
    def advance(s):
        s.t0=time.perf_counter(); up=s.ramp and s.i<=s.ramp[1]; build=s.i%4==0 or s.i==s.ramp[1] if up else s.i in s.builds; s.now=s.ramp[0]*(s.cfl/s.ramp[0])**(s.i/s.ramp[1]) if up else s.cfl; s.residual(build)
        if build: s.matrix(); s.tick("build")
        C.c_int.in_dll(lib,"GAM").value=s.gam; C.c_int.in_dll(lib,"GAM1").value=s.gam1; lib.step(C.byref(s.G),s.La,ci(len(s.keep)),ln(s.n),f(s.dampin)); s.tick("solve")
        lib.add(p(s.Bl),p(s.pl),ln(len(s.pl)),p(s.b),s.nb)
        s.tick("add"); s.i+=1
        if s.sfd: s.damp(); s.tick("sfd")
    def damp(s):
        """Selective frequency damping: no change to a settled flow, whose mean is itself"""
        n=s.nb.value; x=s.b.reshape(-1)[:n]; c=float(np.dot(x,x))**.5; s.fall=c if s.fall is None else s.fall+.1*(c-s.fall)
        if s.i==s.sfdat:
            s.fall0=s.fall
            for b,m in zip(s.grid,s.mean): m[...]=b.conserved_nd
        elif s.i>s.sfdat:
            s.gain=min(max(s.sfd*np.log10(s.fall0/s.fall),0.),s.sfdmax)
            for b,m in zip(s.grid,s.mean): lib.sfd(ln(m.size),f(s.gain),f(1/s.sfdw),p(b.conserved_nd),p(m))
    def run(s,n):
        for _ in range(n): s.advance()
        s.grid.update_cached_conserved(); s.grid.apply_bconds(); return s.grid
