"""shock.py <shape> '<spec>' ...: a normal shock in a choked duct, inviscid, on tetrahedra, against one-dimensional flow"""
import sys; args=sys.argv[1:]; exec(open(__file__.replace("shock.py","fast.py")).read()); import nr; from scipy.optimize import brentq
shape=eval(args[0]); nx=shape[0]; area=lambda M:((1+.2*M*M)/1.2)**3/M; loss=lambda M:(1.2*M*M/(1+.2*M*M))**3.5*(2.4/(2.8*M*M-.4))**2.5
def duct(bump=.15,Ms=1.35,H=.3):
    """The duct, its throat half way and the shock at Mach number Ms past that, started from the one-dimensional flow"""
    x=np.linspace(0,1,nx); A=1-bump*np.sin(np.pi*x)**2; rs=loss(Ms); xs=brentq(lambda s:(1-bump*np.sin(np.pi*s)**2)/(1-bump)-area(Ms),.5,1)
    M=np.array([brentq(lambda M:area(M)-max(a*(rs if s>=xs else 1),1+1e-9),*((1,5) if .5<=s<xs else (1e-3,1))) for s,a in zip(x,A/(1-bump))]); P=np.where(x<xs,1,rs)*1e5*(1+.2*M*M)**-3.5; T=300/(1+.2*M*M)
    a,b,c=np.meshgrid(*(np.linspace(0,1,n) for n in shape),indexing="ij"); B=Block(shape); B.set_x(3*a); B.set_r(5+H*b*(1-bump*np.sin(np.pi*a)**2)); B.set_t((c-.5)*H/5); q=lambda v:np.broadcast_to(v[:,None,None],shape).copy()
    B.set_fluid(PerfectFluid(cp=1004.5,gamma=1.4,mu=1.8e-5,Pr=.72).change_datum(7e4,290.).change_ref(1.,340.,287.)); B.set_Nb(1); B.set_P_T(q(P),q(T)); B.set_Vxrt(np.stack([q(M*np.sqrt(1.4*287*T)),0*a,0*a],-1)); u=UnstructuredBlock.from_structured(B,split=True); u.bconds["i0"]=Inlet(Po=1e5,To=300.); u.bconds["i1"]=Outlet(P=float(P[-1])); return u,x,P,rs,xs,A
if __name__=="__main__":
    u,x,P0,rs,xs,A=duct(); fl=u.nodes.fluid; hi=P0[x>=xs][0]; lo=P0[x<xs][-1]; i=int(np.searchsorted(x,xs)); near=slice(i-12,i+13); print("shape",shape,"shock at x %.3f, stagnation pressure ratio %.4f"%(xs,rs))
    for spec in args[1:]:
        kw=dict(n=300,cfl=100.,sf4=.005,sf2=1.); kw.update(eval("dict(%s)"%spec)); m=mk(K2,u,kw["cfl"]); m.builds=5; m.w=1.; smoothing(m,kw); cycle_kind(2,1); nr.fit(m,.3); T=0.
        for k in range(kw["n"]):
            t=time.perf_counter(); m.advance(); T+=time.perf_counter()-t
            if not m.P.min()>0: print(spec,"DIV",k); break
        else:
            s=lambda v:np.asarray(v,"f8").reshape(shape,order="F"); mean=lambda v:np.trapezoid(np.trapezoid(v,axis=2),axis=1)/(shape[1]-1)/(shape[2]-1); P=mean(s(m.P))*fl.P_ref; G=s(m.state[1]); S=mean(s(fl.get_s(m.rho,m.u))*G)/mean(G); e=lambda v:fl.get_s(*fl.set_P_T(np.float32(v),np.float32(1))); po=np.exp((S[1]-S[-2])*np.log(2)/float(e(1)-e(2)))
            q=(P[near]-lo)/(hi-lo); a,b=q.argmin(),q.argmax()+1; w=np.interp([.1,.5,.9],q[a:b],x[near][a:b])*(nx-1); e=100*(P-P0)/(hi-lo)
            print(spec,"| width %.1f cells, %+.1f from theory | overshoot %.1f%% undershoot %.1f%% | loss of stagnation pressure %+.0f%% | flow, out over in %+.3f%% | last change %.0e | us/node/step %.2f"%(w[2]-w[0],w[1]-xs*(nx-1),max(e[i:i+8].max(),0),max(-e[i-8:i].min(),0),100*((1-po)/(1-rs)-1),100*(mean(G)[-2]*A[-2]/(mean(G)[1]*A[1])-1),abs(m.state[:5]-m.state0[:5]).mean(),1e6*T/kw["n"]/m.r.size),flush=True)
