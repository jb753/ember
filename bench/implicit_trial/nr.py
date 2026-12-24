"""Characteristic inlet and outlet, one-dimensional at each node; `sig` is the relaxation to the target per step."""
import numpy as np
from ember.unstructured_solver import _rho_u,_cons
class NR:
    def __init__(s,b,sig,inlet):
        s.b,s.sig,s.inlet=b,np.float32(sig),inlet; s.i_node,s.r,s.fluid=b.i_node,b.r,b.fluid
    def start(s,cons):
        c=cons[:,s.i_node].copy(); f=s.fluid; s.rho,u=_rho_u(c,s.r); s.P=f.get_P(s.rho,u); s.a=f.get_a(s.rho,u)
        s.Vv=c[1:4]/c[0]; s.Vv[2]/=s.r; s.V=s._along(s.Vv); s.h=f.get_h(s.rho,u)
    def _along(s,V): return (s.b.direction[:,None]*V).sum(0) if s.inlet else V[0]
    def update(s,cons): pass
    def apply(s,cons):
        c=cons[:,s.i_node]; f=s.fluid; rho,u=_rho_u(c,s.r); V=c[1:4]/c[0]; V[2]/=s.r; Z=s.rho*s.a
        dP=f.get_P(rho,u)-s.P; dV=s._along(V)-s.V
        if s.inlet:
            out=dP-Z*dV; inc=2*s.sig*s.rho*(s.b.ho-s.h-.5*s.V**2)/(1+s.V/s.a); P=s.P+.5*(inc+out); Vm=s.V+.5*(inc-out)/Z
            rho,u=f.set_P_s(P,s.b.s); V=s.b.direction[:,None]*Vm
        else:
            out=dP+Z*dV; inc=2*s.sig*(s.b.P-s.P); P=s.P+.5*(inc+out); V[0]=s.V+.5*(out-inc)/Z
            rho,u=f.set_P_s(P,f.get_s(rho,u))
        cons[:,s.i_node]=_cons(rho,u,V,s.r)
def fit(m,sig):
    if not sig: return
    m.bconds=[NR(b,sig,hasattr(b,"direction")) for b in m.bconds]; go=m.advance
    def adv():
        for b in m.bconds: b.start(m.cons)
        go()
    m.advance=adv
