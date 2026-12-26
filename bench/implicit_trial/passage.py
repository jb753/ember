"""A multi-block passage as tetrahedra, or as the hexahedra it has: nodes on joins and periodic faces merged. For tetrahedra each hexahedron is split from its node of least index, so that faces match whichever way the blocks run."""
import numpy as np, ember.grid, ember.block, ember.fluid
from ember.unstructured import UnstructuredBlock,_nodes_like
from ember.unstructured_solver import Inlet,Outlet
Q=np.array([(0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5)]) # faces of a cell, corner i+2j+4k, in order round
class Passage(UnstructuredBlock):
    """Volume whose faces and cells may straddle the periodic join."""
    pitch=None
    def _near(s,xrt):
        t=xrt[...,2]; ref=t.reshape(len(t),-1)[:,0].reshape((-1,)+(1,)*(t.ndim-1)); xrt[...,2]=t-s.pitch*np.round((t-ref)/s.pitch); return xrt
    def _dA_nd(s):
        x=s._nodes._xrt_nd; return ember.block._get_da_poly(s._near(x[s._i_face].astype(np.float64))).astype(np.float32)
    def _orient(s):
        x=s._nodes._xrt_nd; f=s._near(x[s._i_face].astype(np.float64)); c=s._near(x[s.i_cell_node[s._i_face_cell[:,0]]].astype(np.float64)); m=f.mean(1); o=m-c.mean(1); o[:,2]-=s.pitch*np.round(o[:,2]/s.pitch); o[:,2]*=m[:,1]
        flip=np.einsum("fx,fx->f",ember.block._get_da_poly(f),o)<0; i=s._i_face.copy(); i[flip]=i[flip][:,::-1]; i.flags.writeable=False; s._i_face=i
    def _vol_nd(s):
        i=s._i_face[np.abs(s.i_cell_face)-1]; x=s._near(s._nodes._xrt_nd[i].astype(np.float64)); n,ns,nc=i.shape; dA=ember.block._get_da_poly(x.reshape(-1,nc,3)).reshape(-1,ns,3); t=x[...,2].mean((1,2))[:,None,None]
        q=x[...,0].mean(2)*dA[...,0]+.5*x[...,1].mean(2)*dA[...,1]+(x[...,1]*(x[...,2]-t)).mean(2)*dA[...,2]; return (np.sum(q*-np.sign(s.i_cell_face),1)/3).astype(np.float32)
def quads(q):
    m=q.argmin(1)[:,None]; a=np.take_along_axis(q,(m+np.arange(4))%4,1); return np.concatenate([a[:,:3],a[:,[0,2,3]]])
def convert(grid,wall,tol=2e-7,split=True):
    from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    pitch=2*np.pi/grid[0].Nb; X=np.concatenate([np.stack([np.asarray(getattr(b,k),"f8").ravel(order="F") for k in "xrt"],1) for b in grid]); n0=np.cumsum([0]+[b.size for b in grid]); R=X[:,1].mean()*pitch/(2*np.pi); a=2*np.pi*X[:,2]/pitch
    pr=cKDTree(np.stack([X[:,0],X[:,1],R*np.cos(a),R*np.sin(a)],1)).query_pairs(tol*20,output_type="ndarray"); N=len(X); nn,lab=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),(N,N)),directed=False)
    _,first=np.unique(lab,return_index=True); order=np.argsort(first); re=np.empty(nn,int); re[order]=np.arange(nn); ids=re[lab]; first=first[order]
    tets=[]; quads=globals()["quads"] if split else (lambda q:q); P={"hub":[],"casing":[],"inlet":[],"outlet":[],"blade":[]}
    for ib,b in enumerate(grid):
        I=ids[n0[ib]:n0[ib+1]].reshape(b.shape,order="F"); H=np.stack([I[i:i-1 or None,j:j-1 or None,k:k-1 or None].ravel() for k in (0,1) for j in (0,1) for i in (0,1)],1)
        if not split: tets.append(H[:,[0,1,3,2,4,5,7,6]])
        v=H.argmin(1); V=H[np.arange(len(H)),v]
        for q in Q if split else ():
            far=~(q[None]==v[:,None]).any(1); t=quads(H[far][:,q]); tets.append(np.column_stack([np.tile(V[far],2),t]))
        def side(ax,e): n=np.take(I,e,ax); return quads(np.stack([n[:-1,:-1],n[1:,:-1],n[1:,1:],n[:-1,1:]],-1).reshape(-1,4))
        P["hub"].append(side(1,0)); P["casing"].append(side(1,-1))
        if len(b.patches.inlet): P["inlet"].append(side(0,0))
        if len(b.patches.outlet): P["outlet"].append(side(0,-1))
        if ib==wall[0]: P["blade"].append(side(*wall[1:]))
    nodes=_nodes_like(grid[0],nn); nodes._data[:]=np.concatenate([b._data.reshape(b.size,-1,order="F") for b in grid])[first]
    Passage.pitch=pitch; out=Passage.from_cells(nodes,np.concatenate(tets),{k:np.concatenate(q) for k,q in P.items()}); out.first=first; return out,N
def compressor():
    g=ember.grid.Grid.read_emb("/home/jb753/python/turbigen/runs/gallery_fac04/compressor_cascade/iter_0000/grid.emb"); m,N=convert(g,(0,2,0)); o,=g.patches.outlet; Po,To,Al=1e5,300.,51.55383
    fl=ember.fluid.PerfectFluid(cp=1005.,gamma=1.4,mu=1.8e-5,Pr=.7); fl=fl.change_datum(9e4,290.).change_ref(1.05,340.,287.); n=m.nodes; n.set_fluid(fl)
    c=float(g[0].x[0].max() if 0 else .04); z=np.clip(np.asarray(n.x)/c,0,1); P=84.5e3+(90.96e3-84.5e3)*z; T=To*(P/Po)**(2/7); V=np.sqrt(2*1005*(To-T)); ta=1.26+(.665-1.26)*z; Vx=V/np.sqrt(1+ta**2)
    n.set_P_T(P,T); n.set_Vxrt(np.stack([Vx,0*Vx,Vx*ta],-1)); pout=np.unique(np.asarray(o.P)); m.pout=pout; m.rout=np.linspace(float(n.r.min()),float(n.r.max()),pout.size); m.case=(Po,To,Al,float(pout.mean()))
    m.bconds["inlet"]=Inlet(Po=Po,To=To,Alpha=Al); m.bconds["outlet"]=Outlet(P=float(pout.mean())); return m,g,N
def settled(path,split=True):
    """The compressor on the mesh and first guess that turbigen gives, written by `Grid.write_emb`"""
    g=ember.grid.Grid.read_emb(path); m,N=convert(g,(0,2,0),split=split); i,=g.patches.inlet; o,=g.patches.outlet; m.bconds["inlet"]=Inlet(Po=1e5,To=300.,Alpha=float(np.mean(i.Alpha))); m.bconds["outlet"]=Outlet(P=float(np.mean(o.P))); m.wd=np.concatenate([np.asarray(b.wdist).ravel(order="F") for b in g])[m.first]; return m,g,N
def tail_wdist(m,x):
    """Wall distance at the nodes with the blade past `x` metres left out, so that the round trailing edge has the mixing length of a wake. Hub and casing count, as they do for turbigen"""
    from scipy.spatial import cKDTree; n=m.nodes; X,r,t=(np.asarray(getattr(n,k),"f8") for k in "xrt"); w=np.unique(m.i_face[m.patch["blade"]]); w=w[X[w]<x]; q=lambda i,z=0.:np.stack([X[i],r[i],r[i]*(t[i]+z*m.pitch)],1)
    d=cKDTree(np.concatenate([q(w,z) for z in (-1,0,1)])).query(q(slice(None)))[0]; return np.minimum(np.minimum(d,m.wd.max()),np.minimum(r-r.min(),r.max()-r)).astype("f4")
def load(f):
    import pickle; m,Passage.pitch=pickle.load(open(f,"rb")); return m
if __name__=="__main__":
    import passage; compressor,settled,Passage=passage.compressor,passage.settled,passage.Passage
    import time,pickle,sys; t=time.time(); m,g,N=settled(sys.argv[2],split="hex" not in sys.argv) if len(sys.argv)>2 else compressor(); print("structured",N,"merged",m.n_node,"cells",m.n_cell,"case",getattr(m,"case",""),"%.0f s"%(time.time()-t)); S=np.zeros((m.n_cell,3)); f=m.i_cell_face; d=(m.dA_nd[np.abs(f)-1].astype("f8")*-np.sign(f)[...,None]).sum(1); print("vol min/max",m.vol_nd.min(),m.vol_nd.max(),"neighbours a node max",np.diff(m.i_node_node[0]).max());
    vs=sum(float(np.asarray(b.vol,"f8").sum()) for b in g); print("volume structured %.6e tets %.6e"%(vs,float(m.vol.astype("f8").sum()))); print({k:v.size for k,v in m.patch.items()},""); m._cache={}; pickle.dump((m,Passage.pitch),open(sys.argv[1],"wb"))
