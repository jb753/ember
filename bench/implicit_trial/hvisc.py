"""Viscous terms for the marches of the trial, on hexahedra, as the structured solver has them. `HVisc(m, wdist, walls)` for a march `m`, to be used as `visc.Visc`."""
import os, ctypes as C, numpy as np
from visc import Visc,_al,_l,_p,_f,_n
_h=C.CDLL(os.path.dirname(os.path.abspath(__file__))+"/hviscous.so")
class HVisc(Visc):
    def __init__(s,m,wdist,walls,Omega_wall=0.):
        b=m.block; s.m,s.b=m,b; nc=s.nc=b.n_cell; n=m.r.size; nb=-(-nc//8)*8; cn,cf,fn=b.i_cell_node,b.i_cell_face,b.i_face; fi=np.abs(cf)-1; dA=np.ascontiguousarray(b.dA_nd,"f4"); V=np.asarray(b.vol_nd)
        # Corners by bits: bit d is set off the near face of direction d, the near ones being those with the first node
        on=np.stack([(fn[fi]==cn[:,a,None,None]).any(2) for a in range(8)],1); near=np.argsort(~on[:,0],axis=1,kind="stable")[:,:3]; row=np.arange(nc)[:,None]
        bit=~np.stack([on[np.arange(nc),:,near[:,d]] for d in range(3)],2); place=(bit*[1,2,4]).sum(2); s.c8=np.zeros((nb+32,8),"i4"); s.c8[row,place]=cn; assert (np.sort(place,1)==np.arange(8)).all()
        at=np.empty((nc,8),int); at[row,place]=np.arange(8); far=np.stack([(on[np.arange(nc),at[:,1<<d]]&~on[:,0]).argmax(1) for d in range(3)],1); assert not (on[row,:,near]&on[row,:,far]).any()
        side=np.stack([near,far],2).reshape(nc,6); out=-np.sign(cf)[row,side][...,None]*dA[fi[row,side]].astype("f8")
        G=np.zeros((nb,18)); G[:nc]=(out/(4*V[:,None,None])).reshape(nc,18); s.G=_al(nb//8,18,8); s.G[:]=G.reshape(-1,8,18).transpose(0,2,1)
        s.g=np.ascontiguousarray(2*((.5*(out[:,1::2]-out[:,::2]))**2).sum(2)/V[:,None],"f4"); s.S=_al(nb,16); s.W=_al(b.n_face,4); s.mt=_al(nb); s.N=_al(n,8); s.N[:,5]=m.r; s.N[:,6]=np.asarray(wdist)/b.nodes.L_ref; s.F=_al(n,8); s.wd=np.zeros(n,"f4"); s.Omw=Omega_wall
        fc=np.array(b.i_face_cell,"i4"); fc[:,1]=np.where(fc[:,1]<0,fc[:,0],fc[:,1]); s.fc=np.concatenate([fc,np.zeros((32,2),"i4")]); s.fn=np.ascontiguousarray(fn,"i4"); s.cf=np.ascontiguousarray(cf,"i4"); s.dA=dA
        fl=b.nodes.fluid; L=b.nodes.L_ref; s.mu,s.cp,s.ka=float(fl._mu_nd)/L,float(fl._cp_nd),float(fl._kappa_nd)/L; s.Prt=1.; q=lambda u:float(np.ravel(fl.get_T(np.ones(1,'f4'),np.full(1,u,'f4')))[0]); s.icv=q(1.)-q(0.); s.T0=q(0.)
        f=np.concatenate([b.patch[w] for w in walls]) if walls else np.empty(0,int); s.wf=np.ascontiguousarray(f,"i4"); c=b.i_face_cell[f].max(1); w=fn[f]; cc=cn[c]; off=cc[(cc[:,:,None]!=w[:,None]).all(2)].reshape(-1,4); s.wn=np.ascontiguousarray(np.column_stack([w,off]),"i4")
        A=np.linalg.norm(dA[f],axis=1); sg=np.sign(cf[c][fi[c]==f[:,None]]); s.A=np.ascontiguousarray(np.column_stack([A,V[c]/A,sg]),"f4"); s.T=np.zeros(f.size,"f4"); s.yp=np.zeros(f.size,"f4")
    def force(s):
        """Viscous part of the residual of the flow as it is"""
        s.load(); s.wd[:]=0
        if getattr(s,'off',0): return s.F.T
        _h.stress(_n(s.nc),_p(s.c8),_p(s.G),_p(s.N),_f(s.mu),_f(s.cp),_f(s.ka),_f(s.Prt),_p(s.S),_p(s.mt)); _h.faces(_n(s.fn.shape[0]),_p(s.fn),_p(s.fc),_p(s.dA),_p(s.N),_p(s.S),_f(s.m.Omega),_p(s.W))
        if s.wn.size: _h.wall(_n(s.wn.shape[0]),_p(s.wf),_p(s.wn),_p(s.A),_p(s.N),_f(s.m.Omega),_f(s.Omw),_f(s.mu),_p(s.W),_p(s.wd),_p(s.T),_p(s.yp))
        _h.nodes(_n(s.nc),_p(s.c8),_p(s.cf),_p(s.W),_p(s.F)); return s.F.T
    def setlinks(s,st,nb):
        """Where each cell's edges are in the rows of the matrix"""
        n=s.m.r.size; key=np.repeat(np.arange(n,dtype="i8"),np.diff(st))*n+nb; c=s.c8[:s.nc].astype("i8"); at=[]
        for d in range(3):
            lo=[a for a in range(8) if not a>>d&1]
            for a in lo: i,j=c[:,a],c[:,a|1<<d]; at+=[np.searchsorted(key,i*n+j),np.searchsorted(key,j*n+i)]
        s.at=np.ascontiguousarray(np.stack(at,1),"i4"); s.kv=np.zeros(nb.size,"f4")
    def links(s,slope=1.): _h.links(_n(s.nc),_p(s.at),_p(s.g),_p(s.mt),_f(s.mu),_f(slope),_n(s.kv.size),_p(s.kv)); return s.kv
