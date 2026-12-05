SI units: m, N, Pa."""
from dolfin import *
from ffc.quadrature.deprecation import QuadratureRepresentationDeprecationWarning
import os
import warnings

# ---- model definition ----
E = 3.0e10                     # Pa
nu = 0.3
lam = E*nu/((1 + nu)*(1 - 2*nu))
mu = E/(2*(1 + nu))

sigma_u = 4.0e5                # Pa
r0 = sigma_u/sqrt(E)           # Pa^(1/2), initial damage threshold
H = 0.5

b_max = (0.0, 0.0, -9.81*2.5e3)    # maximum dead load, N/m^3

# ---- discretisation ----
n, nsteps = 6, 20
order = 1
degree = 2*order

parameters["form_compiler"]["representation"] = "uflacs"
warnings.simplefilter("ignore", QuadratureRepresentationDeprecationWarning)
parameters["form_compiler"]["quadrature_degree"] = degree

L = 12.0
mesh = BoxMesh(Point(0, 0, 0), Point(L, 1, 1), 12*n, n, n)

V = VectorFunctionSpace(mesh, "CG", order)
Qe = FiniteElement("Quadrature", mesh.ufl_cell(), degree=degree, quad_scheme="default")
Q = FunctionSpace(mesh, Qe)                 # history at Gauss points
DG = FunctionSpace(mesh, "DG", order)       # for output of damage, threshold
T = TensorFunctionSpace(mesh, "DG", order - 1)   # strain and stress output

dxm = dx(domain=mesh, metadata={"quadrature_degree": degree,
                                "quadrature_scheme": "default"})

# supportA (x = 0) and supportB (x = L): all components fixed
supports = CompiledSubDomain("on_boundary && (near(x[0], 0) || near(x[0], L))", L=L)
bc = DirichletBC(V, Constant((0.0, 0.0, 0.0)), supports)

u = Function(V, name="uh")
du, v = TrialFunction(V), TestFunction(V)

r_old = Function(Q)
r_old.interpolate(Constant(r0))

factor = Constant(0.0)
b = factor*Constant(b_max)

# ---- constitutive law ----
def eps(w):
    return sym(grad(w))

def sigma_e(e):
    return lam*tr(e)*Identity(3) + 2*mu*e

def tau(e):
    return sqrt(lam*tr(e)**2 + 2*mu*inner(e, e))

def q(r):
    return r0 + H*(r - r0)

def new_state(e):
    t = tau(e)
    damaged = gt(t, r_old)
    r = conditional(damaged, t, r_old)
    d = 1 - q(r)/r          # equals the old damage if r is unchanged
    return damaged, r, d

damaged, r_new, d_new = new_state(eps(u))

# residual
stress = (1 - d_new)*sigma_e(eps(u))
Res = inner(eps(v), stress)*dxm - dot(v, b)*dxm

# consistent tangent, written out as in the Julia code
c_inc = conditional(damaged,
                    (q(r_new) - H*r_new)*inner(sigma_e(eps(u)), eps(du))/r_new**3,
                    0.0)
dstress = (1 - d_new)*sigma_e(eps(du)) - c_inc*sigma_e(eps(u))
Jac = inner(eps(v), dstress)*dxm

problem = NonlinearVariationalProblem(Res, u, bc, Jac)
solver = NonlinearVariationalSolver(problem)
prm = solver.parameters["newton_solver"]
prm["linear_solver"] = "mumps"
prm["relative_tolerance"] = 1e-8
prm["absolute_tolerance"] = 1e-6
prm["maximum_iterations"] = 50

# ---- L2 projection from Gauss points ----
def project_gauss(expr, space, target, representation="uflacs"):
    w, z = TrialFunction(space), TestFunction(space)
    # LocalSolver only accepts UFL forms, so switch the global setting briefly
    parameters["form_compiler"]["representation"] = representation
    local = LocalSolver(inner(w, z)*dxm, inner(expr, z)*dxm)
    parameters["form_compiler"]["representation"] = "uflacs"
    local.factorize()
    local.solve_local_rhs(target)

r_tmp = Function(Q)
dh = Function(DG, name="damage")
rh = Function(DG, name="threshold")
epsi = Function(T, name="epsi")
sig = Function(T, name="sigma_elast")

os.makedirs("results/damage", exist_ok=True)
files = {f.name(): File("results/damage/%s.pvd" % f.name())
         for f in (u, epsi, dh, rh, sig)}

# ---- load stepping ----
for step in range(1, nsteps + 1):
    factor.assign(step/float(nsteps))
    print("\n+++ Load factor %.3f, step %d of %d +++" % (float(factor), step, nsteps))
    solver.solve()

    # update the state variable (irreversible threshold)
    # uflacs generates broken C++ for forms with test functions on Q
    project_gauss(r_new, Q, r_tmp, representation="quadrature")
    r_old.assign(r_tmp)

    # output
    project_gauss(1 - q(r_old)/r_old, DG, dh)
    project_gauss(r_old, DG, rh)
    epsi.assign(project(eps(u), T))
    sig.assign(project(sigma_e(eps(u)), T))
    for f in (u, epsi, dh, rh, sig):
        files[f.name()] << (f, float(step))

    r_max = r_old.vector().max()
    print("max downward displacement = %.4e m, max damage = %.4f"
          % (-u.vector().min(), 1 - q(r_max)/r_max))
