exec(open(__file__.replace("check_fast.py","fast.py")).read())
b=make_duct((25,17,17),bump=.15,swirl=.3,jitter=.3); b.nodes.set_Omega(.4); m=mk(K,b); n=m.r.size; rng=np.random.default_rng(0)
m.state[:5]*=1+.05*rng.standard_normal((5,n)); m.apply_bconds(); m.update_pressure(); m.update_timestep(); u0=(m.P/(m.rho*m.gm1)-m.u).astype("f4")
lib.assemble(C.byref(m.La,0),p(m.Sf),p(m.q),p(m.rho),p(m.a),p(m.r),f(m.Omega),f(m.gm1),p(u0),p(m.dt_node),f(m.icfl),f(m.w),f(m.ef),p(m.iw),p(m.proj),p(m.hide))
for l in range(len(m.L)-1): lib.galerkin(C.byref(m.La,l*C.sizeof(Lev)),C.byref(m.La,(l+1)*C.sizeof(Lev)))
o={k:m.keep[1][k].copy() for k in ("M","D","Di")}; m.update_residual(); R=np.asfortranarray(m.resid+0); R[5:]=0
m.keep[0]["b"][:]=R; lib.projR(n,p(m.iw),p(m.proj),p(m.r),f(m.Omega),p(m.keep[0]["b"])); lib.cycle(m.La,len(m.L),1,f(1.),1,1); x=m.keep[0]["x"].copy(order="F"); lib.projR(n,p(m.iw),p(m.proj),p(m.r),f(m.Omega),p(x))
m.fbuild(u0); e=lambda a,b: abs(a-b).max()/abs(a).max()
print("coarse M %.1e D %.1e Di %.1e"%tuple(e(o[k],m.keep[1][k]) for k in ("M","D","Di")))
y=np.zeros_like(x,order="F"); m.frun(R,y); print("solution after a cycle, by component:",*["%.1e"%e(x[c],y[c]) for c in range(5)],"walls %d hidden %d of %d"%((m.iw>=0).sum(),m.hide.sum(),n))
Di0=m.keep[0]["Di"][:25*n].reshape(n,5,5).transpose(0,2,1); Dn=m.fk["Di"].reshape(n,5,8)[:,:,[1,2,3,0,5]].transpose(0,2,1); w=m.iw>=0
print("Di interior %.1e"%e(Di0[~w],Dn[~w])); E=m.fk["E"].reshape(-1,8); row=np.repeat(np.arange(n),np.diff(m.st)); k=np.flatnonzero(~w[row]&~w[m.nb]&(m.hide[m.nb]==0))[1234]; i,j=row[k],m.nb[k]
M0=m.keep[0]["M"][25*k:25*k+25].reshape(5,5).T; X=m.fk["X"].reshape(-1,8)[j][[1,2,3,0,5]]; pp=m.fk["p"].reshape(-1,8)[j]; un,Sx,Sr,SR,a_,e_,g1,g2=E[k]; un=-un; u=np.array([-un,Sx,Sr,SR*pp[5],0]); Y=np.array([0,Sx,Sr,SR,un]); M1=a_*np.eye(5)+np.outer(X,e_*u+g1*pp[:5])+np.outer(Y,e_*pp[:5]+g2*u); print("one block %.1e"%e(M0,M1)); print(np.array2string(M1/M0,precision=3))
lib.cycle(m.La,1+0*len(m.L),1,f(1.),1,1)
