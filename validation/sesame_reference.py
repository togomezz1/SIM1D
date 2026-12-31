"""Genera los datos de referencia de tests/data/ con Sesame (NIST).

No hace falta para usar SIM1D. Requiere: pip install "numpy<2" scipy git+https://github.com/usnistgov/sesame
Uso: python sesame_reference.py 3.9   (o 4.3)   -> imprime V, J oscuridad, J con luz
"""
import os, tempfile
import numpy as np, sesame, sys
tmp = tempfile.mkdtemp()
# Ventana n / absorbedor p; mismos parámetros que tests/test_sesame.py
L=np.concatenate((np.linspace(0,5e-6,60,endpoint=False),np.linspace(5e-6,1.5e-4,500,endpoint=False),np.linspace(1.5e-4,2.05e-4,100)))
s=sesame.Builder(L); J=5e-6
win=lambda x:x<J; ab=lambda x:x>=J
s.add_material(dict(Nc=2.2e18,Nv=1.8e19,Eg=2.4,epsilon=10,Et=0,mu_e=100,mu_h=25,tau_e=1e-9,tau_h=1e-9,affinity=4.2),win)
s.add_material(dict(Nc=8e17,Nv=1.8e19,Eg=1.5,epsilon=9.4,Et=0,mu_e=320,mu_h=40,tau_e=1e-8,tau_h=1e-8,affinity=float(sys.argv[1])),ab)
s.add_donor(1e17,win); s.add_acceptor(1e15,ab)
s.contact_type('Ohmic','Ohmic'); s.contact_S(1e7,1e7,1e7,1e7)
g=lambda x: 1e17*3e4*np.exp(-3e4*(x-J))*(x>=J)
eq=sesame.solve(s,compute='Poisson',verbose=False)
V=np.arange(0,0.96,0.05)
Jd=sesame.IVcurve(s,V,os.path.join(tmp, 'd'),guess=eq,verbose=False)*s.scaling.current*1e3
s.generation(g)
Jl=sesame.IVcurve(s,V,os.path.join(tmp, 'l'),guess=eq,verbose=False)*s.scaling.current*1e3
print(np.c_[V,Jd,Jl])
