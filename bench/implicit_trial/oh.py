"""oh.py '<spec>' ...: explicit (cls='D') or implicit on the compressor passage; saves the pressure history of chosen steps"""
import os; exec(open(__file__.replace("oh.py","fast.py")).read()); sys.path[:0]=[O]; import nr,passage,types
def make(kw):
    g=passage.load(O+"oh.pkl")
    if kw["cls"]=="D": m=D(g,UnstructuredSolver(cfl=kw["cfl"],fac_mgrid=kw["fac"]))
    else: m=mk(globals()[kw["cls"]],g,kw["cfl"]); m.builds=kw["builds"]; m.w=kw["w"]; m.ef=kw["ef"]; m.conf=m.conf if kw["dampin"] is None else types.SimpleNamespace(**{**vars(m.conf),"dampin":kw["dampin"]})
    m.bconds[1].P[:]=np.interp(m.bconds[1].r*float(g.nodes.L_ref),g.rout,g.pout)/m.fluid.P_ref; nr.fit(m,kw["sig"]); m.nh,m.i0=kw.get("nh",5),kw.get("i0",25); X=np.asarray(g.nodes.x); m.ze=np.flatnonzero((X>.09)&(X<.1)); return m,g
if __name__=="__main__" and len(sys.argv)>2:
    kw=dict(cls="K2",n=60,builds=5,cfl=1000.,sig=.3,w=1.,ef=.05,fac=.25,dampin=None,save=None,ev=1); kw.update(eval("dict(%s)"%sys.argv[-1])); m,g=make(kw); N=m.r.size; H=[]; Ps=[]; T=0.; head=1e5-84.5e3
    for i in range(kw["n"]):
        t=time.perf_counter(); m.advance(); T+=time.perf_counter()-t
        if not m.P.min()>0: b=np.argmax(~(m.P>0)); print(sys.argv[-1],"DIV at",i,"x %.4f r %.4f t %.5f"%tuple(float(getattr(g.nodes,k)[b]) for k in "xrt")); break
        if i%kw["ev"]==0: c=m.get_convergence(); H.append((i,c.mdot[1]/c.mdot[0]-1,c.s[1]-c.s[0],c.mdot[1],c.residual[4],T,float(np.degrees(np.arctan2((m.state[3,m.ze]/m.r[m.ze]).mean(dtype="f8"),m.state[1,m.ze].mean(dtype="f8")))))); Ps.append(m.P.copy())
    H=np.array(H); q=max(1,len(H)//14)
    print(sys.argv[-1],"| us/node/step %.3f"%(1e6*T/kw["n"]/N),"| err 1e-3",*["%+.1f"%(1e3*x) for x in H[::q,1]],"| s",*["%.1e"%x for x in H[::2*q,2]],"| mdot",*["%.4f"%x for x in H[::2*q,3]],"| change",*["%.0e"%x for x in H[::2*q,4]],"| exit angle",*["%.2f"%x for x in H[::q,6]],"| drops",getattr(m,"ndrop",0),flush=True)
    if kw["save"]: np.savez(O+kw["save"],P=np.array(Ps),H=H,state=m.state,U0=m.state0)
