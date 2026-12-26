"""ohv.py <passage pickle> '<spec>' ...: viscous compressor passage. solver='im', 'ex', or 'file' for a structured solution on the same mesh"""
import sys; args=sys.argv[1:]; exec(open(__file__.replace("ohv.py","hexes.py")).read().split('if __name__=="__main__"')[0]); import nr,passage,dataclasses  # With the marches of `fast.py`
class Met:
    """Flow, exit angle, and loss T ds / U^2 with U at Mach 0.6, from the nodes"""
    def __init__(s,u): s.f=u.nodes.fluid; s.q=[u.i_face[u.patch[k]] for k in ("inlet","outlet")]; s.A=[u.dA_nd[u.patch[k]][:,0].astype("f8") for k in ("inlet","outlet")]; s.k=float(u.nodes.fluid.rho_ref*u.nodes.fluid.V_ref)*u.nodes.L_ref**2*float(u.nodes.Nb)
    def __call__(s,rho,u,Vx,Vt):
        S=s.f.get_s(rho.astype("f4"),u.astype("f4")); T=s.f.get_T(rho.astype("f4"),u.astype("f4")); o=[]
        for q,A in zip(s.q,s.A): w=(rho*Vx)[q].mean(1)*A; m=w.sum(); a=lambda x:(x[q].mean(1)*w).sum()/m; o.append((abs(m)*s.k,np.degrees(np.arctan2(a(Vt),a(Vx))),a(S),a(T),a(s.f.get_a(rho.astype("f4"),u.astype("f4")))))
        i,e=o; return e[0],i[0]/e[0]-1,e[1],e[3]*(e[2]-i[2])/(.6*i[4])**2
def nodal(g,z,u):
    """State of the structured solution `z` at the nodes of the passage, over the references"""
    f=u.nodes.fluid; q={k:np.concatenate([z["%s%d"%(k,i)].ravel(order="F") for i in range(8)])[u.first] for k in ("P","T","Vx","Vr","Vt","mu_turb") if "%s0"%k in z}; rho,e=f.set_P_T((q["P"]/f.P_ref).astype("f4"),(q["T"]/f.T_ref).astype("f4")); return np.asarray(rho,"f8"),np.asarray(e,"f8"),q["Vx"]/f.V_ref,q["Vt"]/f.V_ref,q
if __name__=="__main__":
    u=passage.load(args[0]); hexes=u.i_face.shape[1]==4
    for spec in args[1:]:
        kw=dict(solver="im",n=200,ev=1,cfl=None,sig=.3,w=1.,ef=.05,builds=5,blocks=True,sf4=.005,sf2=1.,adaptive=True,fac=.25,save=None,law=None,off=0); kw.update(eval("dict(%s)"%spec)); met=Met(u); H=[]; TT=[]; Tm=0.
        if kw["solver"]=="file": print(spec,"mdot %.3f err %+.1e angle %.3f loss %.5f"%met(*nodal(None,np.load(kw["save"]),u)[:4])); continue
        m=mk(type("T",(globals()[kw.get("cls","HVK" if hexes else "VK")],),{k:kw[k] for k in ("links","group") if k in kw}),u,kw["cfl"] or 1000.,sig=kw["sig"]) if kw["solver"]=="im" else (HVD if hexes else VD)(u,UnstructuredSolver(cfl=kw["cfl"] or 2.5,fac_mgrid=kw["fac"],sf4=kw["sf4"],sf2=kw["sf2"],adaptive_smoothing=kw["adaptive"]))
        if kw["solver"]=="im": m.builds=kw["builds"]; m.w=kw["w"]; m.nc=kw.get("nc",1); m.gam=kw.get("gam",1); m.nu=kw.get("nu",1); m.every=kw["builds"] if isinstance(kw["builds"],int) else 1; m.vstart=kw.get("vstart",10); m.ef=kw["ef"]; m.blocks=kw["blocks"]; smoothing(m,kw)
        m.vevery=kw.get("vevery",1); cycle_kind(kw.get("gam",1),kw.get("gam1",0)); m.nh=kw.get("nh",5); m.i0=kw.get("i0",25); m.set_visc(u.wd,["blade"]); m.vis.off=kw["off"]; nr.fit(m,kw["sig"] if kw["solver"]=="im" else .03)
        for i in range(kw["n"]):
            t=time.perf_counter(); m.advance(); Tm+=time.perf_counter()-t
            if not m.P.min()>0: b=np.argmax(~(m.P>0)); print(spec,"DIV",i,"x %.4f r %.4f"%(u.nodes.x[b],u.nodes.r[b])); break
            if (i+1)%kw["ev"]==0: q=m.state; TT.append(Tm); H.append((i+1,)+met(m.rho.astype("f8"),m.u.astype("f8"),(q[1]/q[0]).astype("f8"),(q[3]/q[0]/m.r).astype("f8")))
        H=np.array(H); near=lambda c,t:next((int(H[q,0]) for q in range(len(H)) if (abs(H[q:,c]-H[-1,c])<t).all()),-1)
        if kw.get("traj"): print(spec[:60],*["%d:%.2f/%.3f/%.2f"%(h[0],h[1],h[3],1e3*h[4]) for h in H[::max(1,len(H)//14)]])
        if kw.get("ref"):
            R=np.load(kw["ref"])["H"][-1]; g=lambda c,t:next((int(H[q,0]) for q in range(len(H)) if (abs(H[q:,c]-R[c])<t).all()),-1); print("REF",spec.split("ref=")[0],"| steps to flow 1% .3% .1%",g(1,.01*R[1]),g(1,.003*R[1]),g(1,.001*R[1]),"angle .3 .2 .1",g(3,.3),g(3,.2),g(3,.1),"loss 5% 3% 1%",g(4,.05*R[4]),g(4,.03*R[4]),g(4,.01*R[4]),"| us/node/step %.3f"%(1e6*Tm/(i+1)/m.r.size),"| end %.3f %.3f %.5f"%tuple(H[-1][[1,3,4]]),flush=True); continue
        for h in H[::max(1,len(H)//12)]: print("   %d mdot %.3f err %+.1e angle %.3f loss %.5f"%tuple(h))
        if len(H): print(spec,"| mdot %.3f err %+.1e angle %.3f loss %.5f"%tuple(H[-1,1:]),"| within of the last: mdot 1%%, .1%% %d %d angle .1 %d loss 1%% %d"%(near(1,.01*H[-1,1]),near(1,.001*H[-1,1]),near(3,.1),near(4,.01*H[-1,4])),"| us/node/step %.3f of it viscous %.3f"%(1e6*Tm/(i+1)/m.r.size,1e6*m.tv/m.nv/m.r.size),"| y+ %.0f %.0f %.0f"%tuple(np.percentile(m.vis.yp,[5,50,95])),flush=True)
        if hasattr(m,"tt"): print("   parts, us/node/step:",*["%s %.3f"%(a,1e6*b/kw["n"]/m.r.size) for a,b in sorted(m.tt.items(),key=lambda z:-z[1])],flush=True)
        if kw["save"]: np.savez(kw["save"],state=m.state,H=H,t=np.array(TT)/m.r.size*1e6,P=m.P,mt=m.vis.mt,yp=m.vis.yp,T=m.vis.T)
