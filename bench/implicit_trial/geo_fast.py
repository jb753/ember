exec(open(__file__.replace("geo_fast.py","fast.py")).read()); import nr
base=dict(shape=(49,17,17),om=0.,cfl=1000.,n=150,sig=.1,builds=5,duct=dict(bump=.1)); last=None
for spec in sys.argv[2:]:
    kw=dict(base); kw.update(eval("dict(%s)"%spec)); key=(kw["shape"],str(kw["duct"]),kw["om"])
    if key!=last: b=make_duct(kw["shape"],split=True,**kw["duct"]); b.nodes.set_Omega(kw["om"]); head=(PO-P_OUT)/b.nodes.fluid.P_ref; last=key; ref=None
    m=mk(K1,b,kw["cfl"]); m.builds=kw["builds"]; m.w=kw.get("w",1.); m.ef=kw.get("ef",.05); nr.fit(m,kw["sig"]); H=[]
    for i in range(kw["n"]):
        m.advance()
        if not m.P.min()>0: break
        H.append(m.P.copy())
    if len(H)<kw["n"]: print(spec,"DIV",i,flush=True); continue
    if ref is None: ref=H[-1]
    d=np.array([rms((x-ref).astype(float))/head for x in H]); first=lambda t: next((q for q in range(len(d)) if (d[q:]<t).all()),"NOT")
    print(spec,"| within 1%%, .1%% of the first case's end at %s %s, end %.0e"%(first(.01),first(.001),d[-1]),"moving %.0e"%(rms((H[-1]-H[-2]).astype(float))/head),flush=True)
