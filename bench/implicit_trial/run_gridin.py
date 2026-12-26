"""run_gridin.py <passage pickle> <grid.emb> '<spec>' ...: the compressor by `gridin.py`, with the flow, exit angle and loss of `ohv.py`. The pickle is for the monitors alone"""
import sys,os,time,numpy as np; args=sys.argv[1:]; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import passage,gridin,ember.grid
t=open(passage.__file__.replace("passage.py","ohv.py")).read(); exec(t[t.index("class Met"):t.rindex("if __name__")]); u=passage.load(args[0]); met=Met(u)
for spec in args[2:]:
    kw=eval("dict(%s)"%spec); n=kw.pop("n",200); save=kw.pop("save",None); g=ember.grid.Grid.read_emb(args[1]); q=gridin.Implicit(g,**kw); H=[]; T=0.; N=q.n; first=np.unique(q.ids,return_index=True)[1]; first.sort()
    for i in range(n):
        t=time.perf_counter(); q.advance(); T+=time.perf_counter()-t; g.update_cached_conserved(); U=np.concatenate([b.conserved_nd.reshape(-1,5,order="F") for b in g])[first].astype("f8"); r=np.concatenate([np.asarray(b.r_nd,"f8").ravel(order="F") for b in g])[first]; V=U[:,1:4]/U[:,:1]; V[:,2]/=r
        H.append((i+1,1e6*T/N)+met(U[:,0],U[:,4]/U[:,0]-.5*(V**2).sum(1),V[:,0],V[:,2]))
        if not np.isfinite(U).all() or not U[:,0].min()>0: print(spec,"DIVERGED at step",i+1,flush=True); break
    else:
        H=np.array(H); by=lambda c,t,e=-1:next((k for k in range(n) if (abs(H[k:,c]-H[e,c])<t).all()),None); show=lambda k:"-" if k is None else "%d steps %.1f"%(H[k,0],H[k,1]); a=by(5,.01*H[-1,5]); b=by(2,.003*H[-1,2])
        print(spec,"| end: flow %.3f inlet over outlet %+.1e angle %.3f loss %.5f"%tuple(H[-1,2:]),"| us/node to loss 1%%: %s, and flow .3%%: %s, flow .1%%: %s"%(show(a),show(max(a,b)),show(by(2,.001*H[-1,2]))),"| us/node/step %.3f, set up %.1f s"%(H[-1,1]/n,q.setup),"levels",q.sizes)
        for h in H[[k for k in (0,2,4,9,14,19,24,29,39,59,99,149,199,399,599) if k<n]]: print("   %4d %6.1f flow %.3f %+.1e angle %.3f loss %.5f"%tuple(h))
        print("   parts, us/node/step:",*["%s %.3f"%(k,1e6*v/n/N) for k,v in sorted(q.tt.items(),key=lambda z:-z[1])],flush=True)
        if save: np.savez(save,H=H,**{"%s%d"%(k,j):np.asarray(getattr(b,k)) for j,b in enumerate(g) for k in ("P","T","Vx","Vr","Vt")})
