"""Checks of visc.c on a thin annular sector of tetrahedra: exact gradients, no force on uniform flow, forces that cancel, C against numpy, and the shear and conduction of tests/test_viscous_stress_scale.py."""
import sys,os; B=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[B,"tests"]; import numpy as np, logging; logging.disable(50)
import ember.block; from ember import util; from ember.fluid import PerfectFluid; from ember.unstructured import UnstructuredBlock; from ember.unstructured_solver import _March,UnstructuredSolver,Inlet,Outlet; from visc import Visc
R0,R1,NB_,MU,PR,CP=1.,1.05,2000,1.8e-5,.72,1005.
def march(shape,jit=0.,Omega=0.):
    b=ember.block.Block(shape=shape); b.set_Nb(NB_); x=util.linmesh3((0.,.05),(R0,R1),(0.,2*np.pi/NB_),shape); h=np.array([.05/(shape[0]-1),.05/(shape[1]-1),2*np.pi/NB_/(shape[2]-1)]); e=np.random.default_rng(0).uniform(-jit,jit,x.shape)*h; e[[0,-1]]=0; e[:,[0,-1]]=0; e[:,:,[0,-1]]=0; x=x+e
    b.set_x(x[...,0]); b.set_r(x[...,1]); b.set_t(x[...,2]); b.set_L_ref(.05); fl=PerfectFluid(cp=CP,gamma=1.4,mu=MU,Pr=PR); b.set_fluid(fl.change_ref(1.16,100.,287.)); b.set_P_T(1e5,300.); b.set_Vx(50.); b.set_Vr(0.); b.set_Vt(0.); b.set_Omega(Omega)
    u=UnstructuredBlock.from_structured(b,split=True); u.bconds["i0"]=Inlet(Po=1.02e5,To=300.); u.bconds["i1"]=Outlet(P=1e5); return _March(u,UnstructuredSolver(cfl=1.)),u
def put(m,u,P,T,V):
    n=u.nodes; f=n.fluid; rho,ui=f.set_P_T(np.broadcast_to(P/f.P_ref,m.r.shape).astype("f4"),np.broadcast_to(T/f.T_ref,m.r.shape).astype("f4")); V=[np.broadcast_to(v,m.r.shape)/f.V_ref for v in V]; m.cons[0]=rho; m.cons[1]=rho*V[0]; m.cons[2]=rho*V[1]; m.cons[3]=rho*V[2]*m.r; m.cons[4]=rho*(ui+.5*(V[0]**2+V[1]**2+V[2]**2)); m.update_pressure()
for shape,jit,Om in (((9,17,5),0.,0.),((9,33,5),0.,0.),((9,17,5),.2,0.),((17,33,9),.2,0.),((33,65,17),.2,0.),((9,17,5),.2,300.)):
    m,u=march(shape,jit,Om); n=u.nodes; f=n.fluid; x,r,t=(np.asarray(getattr(n,k),"f8") for k in "xrt"); v=Visc(m,np.zeros(m.r.size),[]); inner=np.ones(m.r.size,bool); inner[np.unique(u.i_face[u.i_face_cell[:,1]<0])]=0; Vn=np.bincount(v.cn.ravel(),np.repeat(v.V,4)); L=n.L_ref; rm=(R0+R1)/2; ref=f.rho_ref*f.V_ref**2/L if hasattr(f,"rho_ref") else None
    D=lambda y:-np.einsum("cax,ca->cx",v.Sa,y[v.cn])/(3*v.V)[:,None]; out=[abs(D(x/L)-[1,0,0]).max(),abs(D(r/L)-[0,1,0]).max(),abs(D(t*rm/L)*np.array([1,1,1.])-np.c_[0*v.V,0*v.V,rm/r[v.cn].mean(1)]).max()]
    W=np.prod([np.sin(np.pi*(y-y.min())/np.ptp(y))**2 for y in (x,r,t)],0); P=1e5+2e4*x; put(m,u,P,300.,(0.,0.,0.)); m.update_residual(); Ri=m.resid[1]/Vn; dp=2e4*L/f.P_ref; scale=np.median(Ri[inner])/-dp
    put(m,u,1e5,300.,(100.,0.,0.)); a=v.force().copy();
    # a flow with everything in it, C against numpy
    v.N[:,6]=.3; q=np.random.default_rng(1).normal(size=(4,m.r.size)); put(m,u,1e5,300+q[3],(50+q[0],q[1],20+q[2])); F=v.force().astype("f8").copy(); G=v.plain(); v.N[:,6]=0
    same=max(abs(F[k]-G[k]).max()/abs(G[k]).max() for k in range(1,5)); cancel=max(abs(F[k].sum())/abs(F[k]).sum() for k in (1,2,3,4))
    c=4e4; put(m,u,1e5,300.,(c*(r-R0)**2,0.,0.)); fx=v.force()[1]/Vn*(f.rho_ref*f.V_ref**2/L); ex=2*MU*c*(2*r-R0)/r; b=4e3; put(m,u,1e5,300+b*(r-R0)**2,(0.,0.,0.)); qx=v.force()[4]/Vn*(f.rho_ref*f.V_ref**3/L); k=MU*CP/PR; eq=2*k*b*(2*r-R0)/r
    s=lambda a,e: "mean %+.4f rms %.4f"%((a/e-1)[inner].mean(),(a/e-1)[inner].std())
    print(shape,"jitter",jit,"Omega",Om,"| gradient errors",*["%.0e"%y for y in out],"| inviscid scale %.4f"%scale,"| uniform %.0e"%(abs(a[1:5]).max()/abs(F[1:5]).max()),"| C-numpy %.0e cancel %.0e"%(same,cancel),"| shear",s(fx,ex),"| heat",s(qx,eq),"| smooth weight %+.4f %+.4f"%tuple(((W*Vn*a).sum()/(W*Vn*e).sum()-1) for a,e in ((fx,ex),(qx,eq))),flush=True)
