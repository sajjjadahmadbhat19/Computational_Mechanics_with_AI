"""Quasi-static bending of a viscoelastic (Zener) cantilever, legacy FEniCS.
Units: micrometer, ms, mN, GPa (= mN/micrometer^2)."""
from dolfin import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# geometry
L, b, h = 20.0, 2.0, 2.0

# material (same as the indentation script)
K = 90.0                 # bulk modulus
E1, E2 = 200.0, 200.0    # act as 2*shear modulus
mu = 2.0E5               # viscosity, GPa ms

# loading: ramp up, hold, ramp down, hold
P = 0.01                 # total tip force, mN
t_ramp, t_unload, t_end, dt = 100.0, 10000.0, 20000.0, 50.0

mesh = BoxMesh(Point(0, 0, 0), Point(L, b, h), 40, 4, 4)
V = VectorFunctionSpace(mesh, 'CG', 2)    # quadratic: avoids locking in bending
T = TensorFunctionSpace(mesh, 'DG', 1)    # history variables, element-wise

clamp = CompiledSubDomain('near(x[0], 0) && on_boundary')
tip = CompiledSubDomain('near(x[0], l) && on_boundary', l=L)
facets = MeshFunction('size_t', mesh, 2, 0)
tip.mark(facets, 1)
ds_ = Measure('ds', domain=mesh, subdomain_data=facets)
dx_ = Measure('dx', domain=mesh, metadata={'quadrature_degree': 2})

bc = DirichletBC(V, Constant((0., 0., 0.)), clamp)
traction = Constant((0., 0., 0.))

du, v = TrialFunction(V), TestFunction(V)
u = Function(V, name='displacement')
s0 = Function(T)         # old deviatoric stress
e0 = Function(T)         # old deviatoric strain

I = Identity(3)
def eps(w): return sym(grad(w))
def dev_eps(w): return eps(w) - tr(eps(w))/3.0*I

# backward Euler for  s + (mu/E2) ds/dt = E1 e + mu (E1+E2)/E2 de/dt
den = E2*dt + mu
ca, cb, cc = mu/den, E1*E2*dt/den, mu*(E1+E2)/den

def dev_stress(w):
    e = dev_eps(w)
    return ca*s0 + cb*e + cc*(e - e0)

def stress(w):
    return K*tr(eps(w))*I + dev_stress(w)

Res = inner(stress(du), eps(v))*dx_ - dot(traction, v)*ds_(1)
a, rhs_form = lhs(Res), rhs(Res)

A = assemble(a)          # constant in time, so factorise only once
bc.apply(A)
solver = LUSolver(A)

def load(t):
    if t <= t_ramp:
        return P*t/t_ramp
    if t <= t_unload:
        return P
    if t <= t_unload + t_ramp:
        return P*(1.0 - (t - t_unload)/t_ramp)
    return 0.0

# beam theory reference (Euler-Bernoulli + viscoelastic creep compliance)
def young(G): return 9.0*K*G/(3.0*K + G)
J0 = 1.0/young((E1 + E2)/2.0)     # instantaneous compliance
Jinf = 1.0/young(E1/2.0)          # long-time compliance
tau = mu*(E1 + E2)/(E1*E2)        # creep time, ms
inertia = b*h**3/12.0

def ramp_response(t):
    if t <= 0.0:
        return 0.0
    m = min(t, t_ramp)
    return (Jinf*m - (Jinf - J0)*tau*(np.exp(-(t - m)/tau) - np.exp(-t/tau)))/t_ramp

def beam_theory(t):
    return P*L**3/(3.0*inertia)*(ramp_response(t) - ramp_response(t - t_unload))

os.makedirs('results/cantilever', exist_ok=True)
out = XDMFFile('results/cantilever/displacement.xdmf')
out.parameters['functions_share_mesh'] = True

times, forces, fem, theory = [0.0], [0.0], [0.0], [0.0]
for n in range(1, int(round(t_end/dt)) + 1):
    t = n*dt
    traction.assign(Constant((0., 0., -load(t)/(b*h))))

    rhs_vec = assemble(rhs_form)
    bc.apply(rhs_vec)
    solver.solve(u.vector(), rhs_vec)

    # update history: stress first (needs old e0), then strain
    s_new = project(dev_stress(u), T, solver_type='cg', preconditioner_type='jacobi')
    e_new = project(dev_eps(u), T, solver_type='cg', preconditioner_type='jacobi')
    s0.assign(s_new)
    e0.assign(e_new)

    w_tip = -u(L, b/2.0, h/2.0)[2]     # positive downwards
    times.append(t)
    forces.append(load(t))
    fem.append(w_tip)
    theory.append(beam_theory(t))
    out.write(u, t)
    print('t = %7.0f ms  FEM = %.5f  theory = %.5f' % (t, w_tip, theory[-1]))

seconds = np.array(times)/1000.0
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
ax[0].plot(seconds, np.array(forces)*1000.0, 'k')
ax[0].set_ylabel('tip force in uN')
ax[1].plot(seconds, fem, 'r', label='FEM')
ax[1].plot(seconds, theory, 'k--', label='beam theory')
ax[1].set_ylabel('tip deflection in um')
ax[1].set_xlabel('time in s')
ax[1].legend()
for axis in ax:
    axis.grid(True)
fig.tight_layout()
fig.savefig('results/cantilever/response.png', dpi=150)
