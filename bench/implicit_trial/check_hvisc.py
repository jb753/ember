"""Viscous forces on hexahedra against those of the structured solver on the same flow, node by node: a distorted duct that swirls and turns, and, given a grid and a solution on it, the compressor.
check_hvisc.py [<passage pickle> <grid.emb> <fields.npz>]"""
import sys; args=sys.argv[1:]; sys.argv=["x"]; exec(open(__file__.replace("check_hvisc.py","hexes.py")).read().split('if __name__=="__main__"')[0].replace("__file__","'"+__file__+"'")); import ember.grid,ember.block
def gather(b,Fs):
    o=np.zeros(b.shape+(5,));
    for i in (0,1):
        for j in (0,1):
            for k in (0,1): o[i:i-1 or None,j:j-1 or None,k:k-1 or None]+=Fs
    return o
def compare(name,F,R,groups):
    for g,on in groups.items(): print(name,g,"%d nodes | rms error over rms force, x r rt energy"%on.sum(),*["%.1e"%(np.sqrt(((F[c]-R[c])[on]**2).mean()/(R[c][on]**2).mean())) for c in range(1,5)],"| greatest over greatest",*["%.1e"%(abs((F[c]-R[c])[on]).max()/abs(R[c][on]).max()) for c in range(1,5)],flush=True)
# Duct
from ember.cases import er_for_duct_yplus
kw=dict(ncell=40000,nj=17,nk=17)
for jit,Om in ((0.,0.),(.2,300.)):
    g=build_duct_grid(ER=er_for_duct_yplus(40,**kw),perturb_vx=0.,**kw); b=g[0]; d=np.asarray(b.wdist).copy(); rng=np.random.default_rng(0)
    if jit:
        for k,ax in (("x",0),("r",1),("t",2)):
            q=np.asarray(getattr(b,k)).astype("f8").copy(); h=np.diff(q,axis=ax); w=np.zeros(q.shape); w[1:-1,1:-1,1:-1]=1; lo=np.take(h,range(q.shape[ax]-1),ax); s=np.zeros(q.shape); sl=[slice(None)]*3; sl[ax]=slice(1,-1); a=[slice(None)]*3; a[ax]=slice(1,None); c=[slice(None)]*3; c[ax]=slice(None,-1); s[tuple(sl)]=np.minimum(h[tuple(a)],h[tuple(c)]); getattr(b,"set_"+k)((q+jit*w*s*rng.uniform(-1,1,q.shape)).astype("f4"))
        b.set_Omega(Om); b.set_wdist(d)
    u0=float(np.asarray(b.Vx).mean()); b.set_Vx((u0*np.minimum(d/.02,1.)**(1/7)).astype("f4")); x=np.asarray(b.x); b.set_Vr((.1*u0*np.sin(20*x)).astype("f4")); b.set_Vt((.2*u0*np.cos(9*x)).astype("f4")); b.set_P_T(9.5e4,(290+10*d/d.max()).astype("f4"))
    g.update_sources(False,"fit"); R=gather(b,np.asarray(b.F_body_nd).astype("f8")); u=unstructured_duct(g,False); m=_March(u,UnstructuredSolver(cfl=1.)); m.cons[:]=u.nodes.conserved_nd.T; m.update_pressure()
    order="F" if np.allclose(np.asarray(u.nodes.r),np.asarray(b.r).reshape(-1,order="F")) else "C"; v=HVisc(m,d.reshape(-1,order=order),["j0","j1","k0","k1"],Omega_wall=float(u.nodes.Omega_nd)); F=v.force().astype("f8"); R=np.stack([R[...,c].reshape(-1,order=order) for c in range(5)]); on=np.zeros(m.r.size,bool); on[v.wn.ravel()]=1
    compare("duct jitter %.1f Omega %.0f"%(jit,Om),F,R,{"by walls":on,"others":~on})
if args:
    import passage; u=passage.load(args[0]); g=ember.grid.Grid.read_emb(args[1]); z=np.load(args[2]); N=u.nodes; q={}
    flat=lambda k:np.concatenate([z["%s%d"%(k,i)].ravel(order="F") for i in range(len(g))])[u.first]; N.set_P_T(flat("P"),flat("T")); [getattr(N,"set_"+k)(flat(k)) for k in ("Vx","Vr","Vt")]
    # The blocks take the flow of the nodes, as copies of a node on a join can differ a little in the solution
    from scipy.spatial import cKDTree; X=lambda x,r,t:np.stack([x,r,.5*np.cos(2*np.pi*t/u.pitch)/50,.5*np.sin(2*np.pi*t/u.pitch)/50],1); a=lambda b,k:np.asarray(getattr(b,k),"f8").ravel(order="F"); T=cKDTree(X(*(a(N,k) for k in "xrt"))); R=np.zeros((5,u.n_node)); ats=[]
    for b in g:
        dist,at=T.query(X(*(a(b,k) for k in "xrt"))); assert dist.max()<1e-5,dist.max(); ats.append(at); y=lambda k:np.asarray(flat(k)[at]).reshape(b.shape,order="F"); b.set_P_T(y("P"),y("T")); [getattr(b,"set_"+k)(y(k)) for k in ("Vx","Vr","Vt")]
    g.update_sources(False,"fit"); m=_March(u,UnstructuredSolver(cfl=1.)); m.cons[:]=N.conserved_nd.T; m.update_pressure(); v=HVisc(m,u.wd,["blade"]); F=v.force().astype("f8")
    fl=[b.fluid for b in (g[0],N)]; sc=[f.rho_ref*f.V_ref**2 for f in fl]; print("references, blocks and nodes: L",g[0].L_ref,N.L_ref,"rho V^2",*sc,"rho V^3",*[f.rho_ref*f.V_ref**3 for f in fl])
    # Every copy of a node on a join has its own cells, so all are added up
    for b,at in zip(g,ats):
        Fs=gather(b,np.asarray(b.F_body_nd).astype("f8"))
        for c in range(5): R[c]+=np.bincount(at,Fs[...,c].ravel(order="F"),m.r.size)
    on=np.zeros(m.r.size,bool); on[v.wn.ravel()]=1; compare("compressor",F,R,{"by walls":on,"others":~on}); print("y+ %.0f %.0f %.0f"%tuple(np.percentile(v.yp,[5,50,95])))
