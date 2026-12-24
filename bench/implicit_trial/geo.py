import sys; spec=sys.argv[1]; sys.argv=["x"]; src=open(__file__.replace("geo.py","mgl.py")).read().split('if __name__')[0]; exec(src); import nr
kw=dict(shape=(49,17,17),om=0.,cfl=1000.,nc=1,kind='pair',n=40,sig=.1,every=5,ex=1500,duct=dict(bump=.1)); kw.update(eval("dict(%s)"%spec))
b=make_duct(kw["shape"],split=True,**kw["duct"]); b.nodes.set_Omega(kw["om"]); head=(PO-P_OUT)/b.nodes.fluid.P_ref
e=D(b,UnstructuredSolver(cfl=2.5,fac_mgrid=.25)); nr.fit(e,.03); E=[]
for i in range(kw["ex"]):
    e.advance()
    if i%10==0: E.append(e.P.copy())
ref=e.P.copy(); dE=np.array([rms((x-ref).astype(float))/head for x in E]);
m=J(b,UnstructuredSolver(cfl=1.,sf_resid=0.,n_levels=0)); m.ef=.05; m.cf=0.; m.ts=0.; m.every=kw["every"]; m.report=(9,); m.setup(kw["cfl"],1.,1,(1.,)); m.setmg(kw["kind"],kw["nc"],1,1.,1,3,.25,60,0); nr.fit(m,kw["sig"]); H=[]
for i in range(kw["n"]):
    m.advance()
    if not m.P.min()>0: print(spec,"DIV",i); sys.exit()
    H.append(m.P.copy())
V=np.array([rms((x-ref).astype(float))/head for x in H]); own=np.array([rms((x-H[-1]).astype(float))/head for x in H]); first=lambda d,t,k: next((q*k for q in range(len(d)) if (d[q:]<t).all()),"NOT")
print(spec,"| P range/head %.2f"%(np.ptp(ref)/head),"| explicit within 1%%, .1%% at %s %s, last 200 moved %.0e"%(first(dE,.01,10),first(dE,.001,10),dE[-21]),"| implicit",first(own,.01,1),first(own,.001,1),"end change %.0e"%own[-2],"| implicit - explicit %.1e"%V[-1],"| levels",*[a for a,_ in m.sizes],"lin",*["%.0e"%(x[1]/x[0]) for x in m.lin],flush=True)

d=(H[-1]-ref).astype(float)/head; d3=d.reshape(kw["shape"]); print("   by station, rms 1e-3:",*["%.1f"%(1e3*rms(d3[i])) for i in range(0,kw["shape"][0],4)],"| mean",*["%.1f"%(1e3*d3[i].mean()) for i in range(0,kw["shape"][0],8)],"| first, second, last plane %.1f %.1f %.1f"%tuple(1e3*rms(d3[i]) for i in (0,1,-1)))
