"""check_gridin.py <passage pickle of hexahedra> <grid.emb>: the kernels of `gridin.c` against those of `fast.c`, for one matrix and one cycle on the same flow"""
import sys; args=sys.argv[1:]; exec(open(__file__.replace("check_gridin.py","hexes.py")).read().split('if __name__=="__main__"')[0]); import passage,gridin,ember.grid
rel=lambda a,b:"%.1e"%(np.sqrt(((np.asarray(a,"f8")-b)**2).mean()/(np.asarray(b,"f8")**2).mean()))
g=ember.grid.Grid.read_emb(args[1]); q=gridin.Implicit(g,keep_links=True); n=q.n; q.run(int(args[2]) if len(args)>2 else 3); q.residual(True); q.matrix(); nc,nreg,cols,*_=q.size; reg=q.ch["reg"]==1; w=sum(q.ch[k] for k in ("la","lb","ua","ub"))+2*reg; print("set up %.1f s, links %.1f s; nodes %d in %d chunks, nodes in regular chunks %.3f; columns %.1f, nodes %.1f a regular chunk, %.1f, %.1f of the others; levels %s"%(q.setup,q.t1,n,nc,q.ch["m"][reg].sum()/n,w[reg].mean(),q.ch["m"][reg].mean(),w[~reg].mean(),q.ch["m"][~reg].mean(),q.sizes)); la=q.lane; pl=q.first
u=passage.load(args[0]); assert u.n_node==n; m=mk(type("T",(HVK,),dict(links="cell")),u,1000.); cycle_kind(2,1); m.set_visc(u.wd,["blade"]); U=np.concatenate([b.conserved_nd.reshape(-1,5,order="F") for b in g])[q.first]; m.state[:5]=U.T; m.update_pressure(); m.fluid.get_a(m.rho,m.u,out=m.a); m.vis.force()
print("links: rows same",np.array_equal(m.st,q.st_),np.array_equal(m.nb,q.L_["nb"]),"area",rel(q.L_["S"],m.Sf[:,:3]),"wall nodes same",np.array_equal(m.i_wall_node,q.wi),"projection",rel(q.proj.ravel(),m.proj.ravel(order="F")),"groups same",np.array_equal(m.keep[0]["g"],q.keep[0]["g"]))
m.dt_node[:]=q.dt[la]; m.fbuild((m.P/(m.rho*m.gm1)-m.u).astype("f4")); print("state",*[rel(q.st.reshape(10,-1)[k,pl],v) for k,v in ((0,m.q[0]),(4,m.q[3]),(5,m.a),(9,m.fk["p"].reshape(-1,8)[:,0]))],"drag",rel(q.wd[la],m.wd))
D=m.fk["Di"].reshape(n,40); print("inverse of the diagonal",rel(q.Di.reshape(-1,31,8)[la//8,:,la%8][:,[15+k//8 if k%8==0 else (k%8-1)*5+k//8 for k in range(40) if k%8 in (0,1,2,3)]],D[:,[k for k in range(40) if k%8 in (0,1,2,3)]]),"coarse diagonal",rel(q.keep[1]["D"],m.keep[1]["D"]),"coarse blocks",rel(q.keep[1]["M"],m.keep[1]["M"]),"second level",rel(q.keep[2]["M"],m.keep[2]["M"]))
R=np.zeros((8,n),"f4",order="F"); R[:5]=q.b.reshape(5,-1)[:,la]; out=np.zeros((8,n),"f4",order="F"); ref=C.CDLL(gridin.B+"/check.so"); [setattr(C.c_int.in_dll(ref,k),"value",v) for k,v in (("GAM",2),("GAM1",1))]; at=np.argsort(q.rank).astype("i4"); rk=np.argsort(at).astype("i4"); ref.ordered(C.byref(m.Fi),m.La1,len(m.L),p(R),p(m.r),f(m.Omega),p(m.fb),p(out),p(at),p(rk)); gridin.C.c_int.in_dll(gridin.lib,"GAM").value=2; gridin.C.c_int.in_dll(gridin.lib,"GAM1").value=1
gridin.lib.step(gridin.C.byref(q.G),q.La,len(q.keep),ln(n),gridin.f(0.)); print("one cycle, by component",*[rel(q.b.reshape(5,-1)[k,la],out[k]) for k in range(5)])
# Again and again on a fixed residual, for time
for name,go in (("old",lambda:m.frun(R,out)),("new",lambda:gridin.lib.step(gridin.C.byref(q.G),q.La,len(q.keep),ln(n),gridin.f(0.)))):
    t=[]
    for _ in range(12): q.b.reshape(5,-1)[:,la]=R[:5]; t0=time.perf_counter(); go(); t.append(time.perf_counter()-t0)
    print(name,"cycle %.3f us/node"%(1e6*np.median(t)/n))
for name,go in (("old",lambda:m.fbuild((m.P/(m.rho*m.gm1)-m.u).astype("f4"))),("new",q.matrix)):
    t=[]
    for _ in range(5): t0=time.perf_counter(); go(); t.append(time.perf_counter()-t0)
    print(name,"build %.3f us/node"%(1e6*np.median(t)/n))
