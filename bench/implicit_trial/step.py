import os; exec(open(__file__.replace("step.py","fast.py")).read()); import nr
kw=dict(cls="K1",nc=250000,grid={},n=30,builds=5,cfl=1000.,sig=.1,ev=1,prof=1); kw.update(eval("dict(%s)"%sys.argv[-1])); g=unstructured_duct(build_duct_grid(kw["nc"],**kw["grid"]),True); m=mk(globals()[kw["cls"]],g,kw["cfl"]); m.builds=kw["builds"]; nr.fit(m,kw["sig"]); H=[]; N=m.r.size; T=0.
for i in range(kw["n"]):
    t=time.perf_counter(); m.advance(); T+=time.perf_counter()-t
    if i%kw["ev"]==0: c=m.get_convergence(); H.append((i,c.mdot[1]/c.mdot[0]-1,c.s[1]-c.s[0],T))
H=np.array(H); bad=np.flatnonzero((abs(H[:,1])>5e-4)|(abs(H[:,2]-3e-6)>1.2e-5)|~np.isfinite(H[:,1])); k=bad[-1]+1 if bad.size else 0
print(sys.argv[-1],"| N",N,"settles","%d work %.2f us/node"%(H[k,0],1e6*H[k,3]/N) if k<len(H) else "NOT","| per step %.3f"%(1e6*T/kw["n"]/N),"| err",*["%+.1f"%(1e3*x) for x in H[:16,1]],"| end %.1e %.1e"%tuple(H[-1,1:3]),flush=True)
if kw["prof"]: print("   per step:",*["%s %.3f"%(a,1e6*b/kw["n"]/N) for a,b in sorted(m.tt.items(),key=lambda z:-z[1])],flush=True)
