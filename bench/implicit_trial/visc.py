"""Viscous terms for the marches of the trial, on tetrahedra. `Visc(m, wdist, walls)` for a march `m`."""
import os, ctypes as C, numpy as np
_l=C.CDLL(os.path.dirname(os.path.abspath(__file__))+"/viscous.so"); _p=lambda x:x.ctypes.data_as(C.c_void_p); _f=C.c_float; _n=C.c_long
def _al(*shape,t="f4"):
    n=int(np.prod(shape)); b=np.zeros(n+16,t); o=-b.ctypes.data%64//b.itemsize; return b[o:o+n].reshape(shape)
class Visc:
    def __init__(s,m,wdist,walls,Omega_wall=0.):
        """`wdist` in metres at the nodes, `walls` the labels of the patches with no slip"""
        b=m.block; s.m,s.b=m,b; nc=b.n_cell; s.cn=np.ascontiguousarray(b.i_cell_node,"i4"); fc=np.abs(b.i_cell_face)-1; S=b.dA_nd[fc].astype("f8")*-np.sign(b.i_cell_face)[...,None]
        V=b.vol_nd.astype("f8"); fn=b.i_face[fc]; s.Sa=np.empty((nc,4,3))
        for a in range(4): s.Sa[:,a]=(S*((fn!=s.cn[:,a,None,None]).all(2))[...,None]).sum(1)
        s.Sa-=s.Sa.mean(1,keepdims=True); s.V=V
        # outward if the gradient of x is one
        x=(np.asarray(b.nodes.x,"f8")/b.nodes.L_ref)[s.cn]; g=-(s.Sa[...,0]*x).sum(1)/(3*V); assert abs(abs(g)-1).max()<.02,abs(abs(g)-1).max(); assert (np.sign(g)==np.sign(g[0])).all(); s.Sa*=np.sign(g[0])
        o=np.argsort(np.sort(s.cn,1)@np.array([1,0,0,0]),kind="stable"); s.cn,s.Sa,s.V=s.cn[o],s.Sa[o],V[o]; nb=-(-nc//8); G=np.zeros((nb*8,13)); G[:nc,:12]=s.Sa.reshape(nc,12); G[:nc,12]=1/(3*s.V); s.G=_al(nb,13,8); s.G[:]=G.reshape(nb,8,13).transpose(0,2,1); s.c8=np.zeros((nb*8+32,4),"i4"); s.c8[:nc]=s.cn; cn0=np.asarray(b.i_cell_node)
        s.N=_al(m.r.size,8); s.N[:,5]=m.r; s.N[:,6]=np.asarray(wdist)/b.nodes.L_ref; s.mt=_al(nb*8); s.F=_al(m.r.size,8); s.wd=np.zeros(m.r.size,"f4"); s.Omw=Omega_wall
        fl=b.nodes.fluid; L=b.nodes.L_ref; s.mu,s.cp,s.ka=float(fl._mu_nd)/L,float(fl._cp_nd),float(fl._kappa_nd)/L; s.Prt=1.; q=lambda u:float(np.ravel(fl.get_T(np.ones(1,'f4'),np.full(1,u,'f4')))[0]); s.icv=q(1.)-q(0.); s.T0=q(0.)
        f=np.concatenate([b.patch[w] for w in walls]) if walls else np.empty(0,int); s.wf=f; c=b.i_face_cell[f].max(1); w=b.i_face[f]; cc=cn0[c]; off=cc[(cc[:,:,None]!=w[:,None]).all(2)]; s.wn=np.ascontiguousarray(np.column_stack([w,off]),"i4")
        A=np.linalg.norm(b.dA_nd[f],axis=1); s.A=np.ascontiguousarray(np.column_stack([A,3*V[c]/A]),"f4"); s.T=np.zeros(f.size,"f4"); s.yp=np.zeros(f.size,"f4"); s.Aw=b.dA_nd[f]
    def load(s): m=s.m; _l.load(_n(m.r.size),_p(m.state),_p(m.u),_p(m.r),_f(m.Omega),_f(s.icv),_f(s.T0),_p(s.N),_p(s.F))
    def force(s):
        """Viscous part of the residual of the flow as it is"""
        s.load(); s.wd[:]=0
        if getattr(s,'off',0): return s.F.T
        _l.visc(_n(s.cn.shape[0]),_p(s.c8),_p(s.G),_p(s.N),_f(s.m.Omega),_f(s.mu),_f(s.cp),_f(s.ka),_f(s.Prt),_p(s.F),_p(s.mt))
        if s.wn.size: _l.wall(_n(s.wn.shape[0]),_p(s.wn),_p(s.A),_p(s.N),_f(s.m.Omega),_f(s.Omw),_f(s.mu),_p(s.F),_p(s.wd),_p(s.T),_p(s.yp))
        return s.F.T
    def plain(s):
        """The same in double precision, without the walls"""
        s.load(); q=s.N.astype("f8")[s.cn]; D=-np.einsum("cax,cav->cvx",s.Sa,q[...,:4])/(3*s.V)[:,None,None]; u=q[...,:3].mean(1); rho,r,d=(q[...,k].mean(1) for k in (4,5,6)); s_=u[:,2]/r
        L=D[:,:3]; W=np.stack([L[:,2,1]-L[:,1,2]+s_,L[:,0,2]-L[:,2,0],L[:,1,0]-L[:,0,1]]); mt=np.minimum(rho*(.41*d)**2*np.sqrt((W**2).sum(0)),3000*s.mu); t=L+L.transpose(0,2,1); t[:,[0,1,2],[0,1,2]]*=.5; t[:,1,2]-=s_; t[:,2,1]-=s_; t*=(s.mu+mt)[:,None,None]
        u[:,2]+=s.m.Omega*r; h=np.einsum("cv,cvx->cx",u,t)+(s.ka+mt*s.cp/s.Prt)[:,None]*D[:,3]; f=np.concatenate([t,h[:,None]],1); f[:,2]*=r[:,None]; o=np.einsum("cvx,cax->cav",f,s.Sa)*4/3
        F=np.zeros((s.m.r.size,8)); [np.add.at(F[:,k+1],s.cn,o[...,k]) for k in range(4)]; return F.T
    def setlinks(s,st,nb):
        """Where each cell's edges are in the list of neighbours"""
        n=s.m.r.size; row=np.repeat(np.arange(n,dtype="i8"),np.diff(st)); key=row*n+nb; at=np.empty((s.cn.shape[0],12),"i4"); cn=s.cn.astype("i8")
        for e,(a,b) in enumerate(((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))): at[:,2*e]=np.searchsorted(key,cn[:,a]*n+cn[:,b]); at[:,2*e+1]=np.searchsorted(key,cn[:,b]*n+cn[:,a])
        s.at=at; s.kv=np.zeros(nb.size,"f4")
    def links(s,slope=1.): _l.links(_n(s.cn.shape[0]),_p(s.at),_p(s.G),_p(s.mt),_f(s.mu),_f(slope),_n(s.kv.size),_p(s.kv)); return s.kv
