"""The implicit step on hexahedra: the residual of the package, and a matrix on links between pairs of nodes.

A face of a hexahedron takes the mean flux of its four nodes, so the flow into the cells round node i is, linearised, a sum over
all 26 nodes j it shares a cell with of F_j . S_ij. With A the area out of a cell, each pair (i, j) in a cell gets

    S_ij = w * sum over the directions they differ in of (A of the face with i - A of the face with j)

- links='cell': all 28 pairs of a cell with w = 1/8, which is that linearisation but for the difference in area across a cell
- links='face': the edges with w = 1/4 and the diagonals of faces with 1/8, so 18 nodes in place of 26
- links='edge': only the 12 edges, with w = 1/2, so that each stands for the four pairs across the cell in its direction

Both are antisymmetric, as `fast.c` needs, and add up to the same area. Only the way to the answer depends on them.
"""
import types
import os; exec(open(os.path.dirname(os.path.abspath(__file__))+"/fast.py").read()); from hvisc import HVisc
def rows(a,b,n):
    """Compressed rows of neighbours, both ways and ascending, from pairs that may repeat"""
    key=np.unique(np.concatenate([a.astype("i8")*n+b,b.astype("i8")*n+a])); return np.r_[0,np.cumsum(np.bincount(key//n,minlength=n))].astype("i4"),(key%n).astype("i4")
def pairs(block,links):
    """Lower and upper node of every pair in every cell, and the area into the lower one"""
    cn,cf,fn=block.i_cell_node,block.i_cell_face,block.i_face; fi=np.abs(cf)-1; nf=fn[fi]            # cell, face, corner
    on=np.stack([(nf==cn[:,a,None,None]).any(2) for a in range(8)],1)                                # cell, corner, face
    A=-np.sign(cf)[:,:,None]*block.dA_nd[fi].astype("f8"); out=[]
    for a in range(8):
        for b in range(a+1,8):
            d=on[:,a].astype("i1")-on[:,b]; far=np.abs(d).sum(1)//2; k=np.flatnonzero(far<=dict(edge=1,face=2,cell=3)[links])  # Directions they differ in
            if not k.size: continue
            S=np.einsum("cf,cfx->cx",d[k],A[k])*np.array(dict(edge=(0,.5,0,0),face=(0,.25,.125,0),cell=(0,.125,.125,.125))[links])[far[k],None]; i,j=cn[k,a],cn[k,b]; S[i>j]*=-1; out.append((np.minimum(i,j),np.maximum(i,j),S))
    return [np.concatenate(x) for x in zip(*out)]
class H:
    """Mix in before a march of `fast.py`. `links` as above; `group` 'cell' groups nodes by the cells they share, as the package does, or 'edge' """
    links,group="edge","cell"
    def setup(s,*a):
        block,kernels,n=s.block,s.kernels,s.r.size; lo,hi,S=pairs(block,s.links); st,nb=rows(lo,hi,n); row=np.repeat(np.arange(n),np.diff(st)); up=nb>row
        at=np.searchsorted(row[up].astype("i8")*n+nb[up],lo.astype("i8")*n+hi); E=np.stack([np.bincount(at,c,up.sum()) for c in S.T]+[np.zeros(up.sum())]).astype("f4"); E[2]*=.5*(s.r[row[up]]+s.r[nb[up]]); E[3]=s.Omega*E[2]
        s.block=types.SimpleNamespace(i_node_node=(st,nb)); s.kernels=types.SimpleNamespace(residual_args=dict(s=np.asfortranarray(E),i_corner=np.zeros((1,1),"i4"),s_corner=np.zeros((4,1),"f4")))
        super().setup(*a); s.block,s.kernels=block,kernels
        if s.group=="cell" and s.links!="cell": cn=block.i_cell_node; u,v=np.triu_indices(8,1); s.near=rows(cn[:,u].ravel(),cn[:,v].ravel(),n)
class HK(H,K2): pass
class HVK(H,VK):
    """Implicit and viscous"""
    links="cell"
    def set_visc(s,*a): s.vis=HVisc(s,*a); s.vis.setlinks(s.st,s.nb); s.tv=0.; s.nv=0
class HVD(VD):
    """Explicit and viscous"""
    def set_visc(s,*a): s.vis=HVisc(s,*a); s.vis.setlinks(*s.block.i_node_node); s.tv=0.; s.nv=0
def check(jitter=.2,bump=.15):
    """Change of the residual about uniform flow against that of the links, at nodes whose cells are off the boundary, for noise and for a smooth change"""
    b=make_duct((25,13,13),split=False,jitter=jitter,bump=bump); b.nodes.set_Omega(.3); n=b.n_node; x,r,t=np.asarray(b.nodes._xrt_nd).T; inside=np.ones(n,bool)
    for q in b.patch.values(): inside[np.unique(b.i_face[q])]=False
    beside=np.zeros(n,bool); cn=b.i_cell_node; beside[cn[(~inside)[cn].any(1)]]=True; inside&=~beside  # A wall lets no mass through, which the march has by projection and this has not
    for links in ("cell","edge"):
        m=type("T",(HK,),dict(links=links))(b,UnstructuredSolver(cfl=1.,sf_resid=0.,n_levels=0)); m.setup(1000.,1.,1,(1.,)); st,nb,row=m.st,m.nb,np.repeat(np.arange(n),np.diff(m.st)); c0=m.cons.mean(1,dtype="f8"); c0[2]=.1*c0[1]
        def both(c):
            m.cons[:]=c; m.update_pressure(); m.update_residual(); q=m.q.astype("f8"); Sf=m.Sf.astype("f8")[:,:3]; mass=np.einsum("ex,xe->e",Sf,q[4:7][:,nb]); F=np.stack([mass]+[mass*q[k][nb] for k in range(4)]); F[1:4]+=Sf.T*q[7][nb]; F[4]+=m.Omega*Sf[:,2]*q[7][nb]
            return m.resid[:5].astype("f8")-np.array([0,0,1,0,0])[:,None]*m.source,np.stack([np.bincount(row,k,n) for k in F])
        U=np.ones((5,n))*c0[:,None]; U[3]=c0[1]*.2*r; R0,L0=both(U); z=lambda v:(v-v.min())/(v.max()-v.min())
        for name,w in (("noise",np.random.default_rng(1).standard_normal((5,n))),("smooth",np.stack([np.cos(3*z(x)+k)*np.cos(2*z(r)+2*k)*np.cos(2*z(t)+3*k) for k in range(5)]))):
            R,L=both(U*(1+.003*w)); a,l=(R-R0)[:,inside],(L-L0)[:,inside]; print(links,name,"error over the change itself, by component",*["%.3f"%v for v in np.sqrt(((a-l)**2).mean(1)/(a**2).mean(1))],"| links per node %.1f"%(nb.size/2/n))
def march(spec):
    kw=dict(links="edge",group="cell",nc=250000,n=40,cfl=1000.,sig=.3,builds=(0,),ef=.05,w=1.,tet=0,show=1,smooth={}); kw.update(eval("dict(%s)"%spec)); g=unstructured_duct(build_duct_grid(kw["nc"]),bool(kw["tet"])); t=time.perf_counter()
    m=mk(K2 if kw["tet"] else type("T",(HK,),dict(links=kw["links"],group=kw["group"])),g,kw["cfl"]); t=time.perf_counter()-t; m.ef=kw["ef"]; m.w=kw["w"]; m.builds=kw["builds"]; smoothing(m,kw["smooth"]); nr.fit(m,kw["sig"]); h=[]; T=0.; N=m.r.size
    for i in range(kw["n"]):
        t0=time.perf_counter(); m.advance(); T+=time.perf_counter()-t0
        if not m.P.min()>0: print(spec,"| DIVERGED at step",i,"mass error by step",*["%+.1e"%v[1] for v in h[-8:]],flush=True); return
        c=m.get_convergence(); h.append((i,c.mdot[1]/c.mdot[0]-1,c.s[1]-c.s[0],T,c.residual[4]))
    h=np.array(h)
    def by(bad): k=np.flatnonzero(bad); k=k[-1]+1 if k.size else 0; return "%d steps %.1f us/node"%(h[k,0],1e6*h[k,3]/N) if k<len(h) else "NOT"
    em=abs(h[:,1])>5e-4; print(spec,"| N",N,"set up %.0f s"%t,"| settles",by(em|(abs(h[:,2]-3e-6)>1.2e-5)),"| mass alone",by(em),"| %.3f us/node/step"%(1e6*T/kw["n"]/N),"| change",*["%.0e"%v for v in h[::max(1,len(h)//8),4]],"| end mass %+.1e entropy %+.1e change %.1e"%(h[-1,1],h[-1,2],h[-1,4]),"| levels",*[a for a,b in m.sizes],flush=True)
    if kw["show"]: print("   mass, 1e-3:",*["%+.2f"%(1e3*v) for v in h[:24,1]],"\n   parts:",*["%s %.3f"%(a,1e6*b/kw["n"]/N) for a,b in sorted(m.tt.items(),key=lambda z:-z[1])],flush=True)
def geo(spec):
    """Contracting, swirling, rotating duct: implicit against the explicit solver on the same mesh, by rms pressure over po - p_out from the end of each. Dissipation is in the residual for both"""
    kw=dict(tet=0,links="edge",group="cell",shape=(49,17,17),duct=dict(bump=.15,swirl=.3),om=.3,ef=.05,w=1.,n=300,cfl=1000.,sig=.3,builds=5,ex=0,smooth={},save=""); kw.update(eval("dict(%s)"%spec))
    g=make_duct(kw["shape"],split=bool(kw["tet"]),**kw["duct"]); g.nodes.set_Omega(kw["om"]); head=(PO-P_OUT)/g.nodes.fluid.P_ref
    if kw["ex"]: m=D(g,UnstructuredSolver(cfl=2.5))
    else: m=mk(K2 if kw["tet"] else type("T",(HK,),dict(links=kw["links"],group=kw["group"])),g,kw["cfl"]); m.builds=kw["builds"]; m.ef=kw["ef"]; m.w=kw["w"]
    smoothing(m,kw["smooth"]); nr.fit(m,kw["sig"]); h=[]; ch=[]
    for i in range(kw["n"]):
        m.advance()
        if not m.P.min()>0: print(spec,"| DIVERGED at step",i,flush=True); return
        if not kw["ex"] or i%10==0: h.append((i,m.P.copy())); ch.append(m.get_convergence().residual[4])
    e=np.array([np.sqrt(((P-h[-1][1])**2).mean())/head for _,P in h]); by=lambda t:h[np.flatnonzero(e>t)[-1]+1][0]; c=m.get_convergence()
    print(spec,"| steps to 1%%: %d, 0.1%%: %d"%(by(.01),by(.001)),"| end change %.1e mass %+.1e"%(ch[-1],c.mdot[1]/c.mdot[0]-1),"| change",*["%.0e"%v for v in ch[::len(ch)//8]],flush=True)
    if kw["save"]: np.save(kw["save"],h[-1][1]/head)
if __name__=="__main__":
    import nr
    if "check" in sys.argv: check(*[float(v) for v in sys.argv[sys.argv.index("check")+1:]])
    elif sys.argv[2]=="geo": [geo(s) for s in sys.argv[3:]]
    else: [march(s) for s in sys.argv[2:]]
