"""duct_visc.py <nj> <yplus> '<spec>' ...: the viscous duct. solver='struct', 'ex' or 'im'"""
import sys; args=sys.argv[1:]; exec(open(__file__.replace("duct_visc.py","fast.py")).read()); import nr; from ember.cases import er_for_duct_yplus; import ember.solver
nj,yp=int(args[0]),float(args[1]); gkw=eval(os.environ.get("GRID","dict()")); base=dict(ncell=int((nj-1)**2*8*round(3*(nj-1)/16)),nj=nj,nk=nj); base.update(gkw); ER=er_for_duct_yplus(yp,**base)
def grid(): return build_duct_grid(ER=ER,**base)
class Met:
    """Loss, flow, and profile at the outlet from the state at the nodes of the tetrahedra"""
    def __init__(s,u,P1):
        s.u=u; s.o=u.i_face[u.patch["i1"]]; s.i=u.i_face[u.patch["i0"]]; s.So=u.dA_nd[u.patch["i1"]][:,0].astype("f8"); s.Si=-u.dA_nd[u.patch["i0"]][:,0].astype("f8"); s.f=u.nodes.fluid
    def __call__(s,rho,u,Vx,P):
        w=rho*Vx; S=s.f.get_s(rho.astype("f4"),u.astype("f4")); W=[w[q].mean(1)*A for q,A in ((s.i,s.Si),(s.o,s.So))]; m=[abs(x.sum()) for x in W]; s2,s1=((S[q].mean(1)*x).sum()/x.sum() for q,x in ((s.o,W[1]),(s.i,W[0]))); U=(Vx[s.o].mean(1)*W[1]).sum()/W[1].sum(); T=float(s.f.get_T(rho.mean(dtype="f8").astype("f4"),u.mean(dtype="f8").astype("f4")))
        return m[1],m[0]/m[1]-1,T*(s2-s1)/(.5*U*U)
if __name__=="__main__":
    g=grid(); shape=g[0].shape; print("shape",shape,"ER %.3f"%ER,flush=True); wd=np.asarray(g[0].wdist).copy(); F=lambda a:np.asarray(a).reshape(-1,order="F")
    for spec in args[2:]:
        kw=dict(solver="im",n=200,ev=0,cfl=None,sig=.3,w=1.,ef=.05,builds=5,blocks=True,sf4=.008,sf2=.002,fac=.25,save=None); kw.update(eval("dict(%s)"%spec)); kw["ev"]=kw["ev"] or max(1,kw["n"]//200); g=grid(); u=unstructured_duct(g,True); r0=np.asarray(g[0].r); order="F" if np.allclose(np.asarray(u.nodes.r),F(r0)) and np.allclose(np.asarray(u.nodes.x),F(g[0].x)) else "C"; flat=lambda a:np.asarray(a).reshape(-1,order=order); met=Met(u,None); H=[]; Tm=0.
        if kw["solver"]=="struct":
            b=g[0]; sv=ember.solver.Solver(n_step=kw["ev"],n_step_log=kw["ev"],sf4=kw["sf4"],sf2=kw["sf2"],adaptive_smoothing=False,cfl=kw["cfl"] or 4.,fac_mgrid=kw["fac"]);
            for i in range(0,kw["n"],kw["ev"]):
                h=sv.run(g)
                if h.diverged: print(spec,"DIV",i); break
                fl=b.fluid; sc=1/(u.nodes.fluid.V_ref); H.append((i+kw["ev"],)+met(flat(b.rho).astype("f8")/u.nodes.fluid.rho_ref,flat(b.u).astype("f8")/u.nodes.fluid.u_ref if 0 else np.asarray(u.nodes.fluid.set_P_T(flat(b.P)/u.nodes.fluid.P_ref,flat(b.T)/u.nodes.fluid.T_ref)[1]).astype("f8"),flat(b.Vx).astype("f8")*sc,None))
            Vx=flat(b.Vx); extra=""
        else:
            m=mk(VK,u,kw["cfl"] or 1000.,sig=kw["sig"]) if kw["solver"]=="im" else VD(u,UnstructuredSolver(cfl=kw["cfl"] or 2.5,fac_mgrid=kw["fac"],sf4=kw["sf4"],sf2=kw["sf2"]))
            if kw["solver"]=="im": m.builds=kw["builds"]; m.w=kw["w"]; m.ef=kw["ef"]; m.blocks=kw["blocks"]; m.slope=kw.get("slope",2.); import dataclasses; m.conf=dataclasses.replace(m.conf,sf4=kw["sf4"],sf2=kw["sf2"])
            m.set_visc(flat(wd),["j0","j1","k0","k1"]); m.vis.off=kw.get("off",0); m.vevery=kw.get("vevery",1); m.vstart=kw.get("vstart",10); cycle_kind(kw.get("gam",1),kw.get("gam1",0)); nr.fit(m,kw["sig"] if kw["solver"]=="im" else .03)
            for i in range(kw["n"]):
                t=time.perf_counter(); m.advance(); Tm+=time.perf_counter()-t
                if not m.P.min()>0: print(spec,"DIV",i); break
                if (i+1)%kw["ev"]==0: q=m.state; H.append((i+1,)+met(m.rho.astype("f8"),m.u.astype("f8"),(q[1]/q[0]).astype("f8"),None))
            Vx=m.state[1]/m.state[0]*u.nodes.fluid.V_ref; extra="| us/node/step %.3f of it viscous %.3f"%(1e6*Tm/(i+1)/m.r.size,1e6*m.tv/m.nv/m.r.size)+"| y+ %.0f %.0f %.0f"%tuple(np.percentile(m.vis.yp,[5,50,95]))
        H=np.array(H)
        if len(H)<3: continue
        if kw.get("hist"): print("\n".join("   %d mdot %.5f err %+.1e loss %+.4f"%tuple(h) for h in H[::max(1,len(H)//kw["hist"])]))
        near=lambda c,t:next((int(H[q,0]) for q in range(len(H)) if (abs(H[q:,c]/H[-1,c]-1)<t).all()),-1); V3=Vx.reshape(shape,order=order)[-3,:,nj//2]; print(spec,"| mdot %.5f err %+.1e loss %.5f"%tuple(H[-1,1:]),"last half moved %.1e"%(H[-1,3]/H[len(H)//2,3]-1),"| steps to 1%%, .1%% loss %d %d mdot %d %d"%(near(3,.01),near(3,.001),near(1,.01),near(1,.001)),extra,"| profile",*["%.1f"%x for x in V3[:nj//2+1:max(1,nj//16)]],flush=True)
        if kw["save"]: np.savez(kw["save"],Vx=Vx.reshape(shape,order=order),H=H)
