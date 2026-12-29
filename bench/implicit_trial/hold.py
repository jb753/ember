import sys,os; S=os.path.dirname(os.path.abspath(__file__))+"/"; where=sys.argv[1]; sys.argv=["x"]; exec(open(S+"oh.py").read().replace("oh.py","hold.py").split('if __name__=="__main__" and')[0])
kw=dict(cls="K4",n=60,builds=20,cfl=1000.,sig=.3,w=.7,ef=.05,fac=.25,dampin=None); m,g=make(kw); N=m.r.size; ref=np.load(O+"w.7.npz"); X=np.asarray(g.nodes.x); Rr=np.asarray(g.nodes.r); rt=Rr*np.asarray(g.nodes.t); pit=passage.Passage.pitch*Rr
blade=np.unique(g.i_face[g.patch["blade"]]); e=blade[X[blade].argmax() if where=="te" else X[blade].argmin()]; d=rt-rt[e]*Rr/Rr[e]; d-=pit*np.round(d/pit); dist=np.hypot(X-X[e],d); rad=.0015
if where!="none": m.hold=np.flatnonzero(dist<rad); m.kept=ref["state"][:,m.hold]
P0=ref["P"][-1].astype("f8"); vol=np.bincount(g.i_cell_node.ravel(),np.repeat(g.vol_nd.astype("f8")/4,4),N); head=15.5e3/m.fluid.P_ref; H=[]
m.fresh()
for i in range(150):
    m.advance()
    if not m.P.min()>0: print(where,"DIV",i); break
    H.append((np.sqrt((((m.P-P0)/head)**2*vol).sum()/vol.sum()),float(np.degrees(np.arctan2((m.state[3,m.ze]/m.r[m.ze]).mean(dtype="f8"),m.state[1,m.ze].mean(dtype="f8"))))))
H=np.array(H); print(where,"held",0 if m.hold is None else m.hold.size,"nodes, volume share %.4f"%(0 if m.hold is None else vol[m.hold].sum()/vol.sum()),"| P error rms % of head at 10,20,30,40,60,80,100,150:",*["%.2f"%(100*H[min(k,len(H))-1,0]) for k in (10,20,30,40,60,80,100,150)],"| exit angle",*["%.2f"%H[min(k,len(H))-1,1] for k in (10,20,30,40,60,80,100,150)],flush=True)
