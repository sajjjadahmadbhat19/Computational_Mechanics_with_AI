
from dolfin import *
from ufl import indices
xlength=400.0 #[mm]
ylength=1000.0 #[mm]
zlength=1000.0 #[mm]
mesh = BoxMesh(Point(0, 0, 0), Point(xlength, ylength, zlength), 15, 45, 25)
V = VectorFunctionSpace(mesh, 'CG', 1)
cells = MeshFunction('size_t', mesh, 3)
dV = Measure('dx', domain=mesh, subdomain_data=cells)
left = CompiledSubDomain('near(x[0],0) && on_boundary')
right = CompiledSubDomain('near(x[0], length) && on_boundary',length=xlength)
# face x=0 is fixed, face x=xlength is pulled in x, all other faces are free
pull = 500.0 #[mm] total displacement of the pulled face
nsteps = 25 # the pull is applied in increments
u_right = Expression(('d','0.0','0.0'), d=0.0, degree=1)
bc1 = DirichletBC(V, (0.0,0.0,0.0), left)
bc2 = DirichletBC(V, u_right, right)
bc = [bc1,bc2]
# definition for the variational formulation
du = TrialFunction(V)     # Incremental displacement
del_u = TestFunction(V)   # Test function
u  = Function(V)          # Displacement from previous iteration
# material parameters of a silicone gel TSE3062
rho_0 = 1.1E-9 #in ton/mm3
nu = 0.4 #[-]
E = 89.0 #[MPa]
lambada = Constant(E*nu/(1.0+nu)/(1.0-2.0*nu))
mu = Constant(E/(2.0*(1.0+nu)))
i, j, k, l = indices(4)
delta = Identity(3)

def stored_energy(g_u):
	F = delta + g_u
	return as_tensor(lambada*1.0/2.0*ln(det(F))**2 + mu*(F[j,i]*F[j,i]/2.0 - delta[i,i]/2.0 - ln(det(F)) ), [])

grad_u = variable(grad(u))
stored = stored_energy(grad_u)
f = Constant((0.0,0.0,0.0)) # body force
Form = (rho_0*f[i]*del_u[i] - diff(stored,grad_u)[i,j]*grad(del_u)[i,j] )*dV
Gain = derivative(Form,u,du)
pwd = 'results/CR03/'
file = File(pwd+'pull_displacement.pvd')
u.rename('Displacement', 'Displacement')
file << (u, 0.0)
for step in range(1, nsteps+1):
	u_right.d = pull*step/nsteps
	print('step', step, 'of', nsteps, ': pull =', u_right.d, 'mm')
	solve(Form == 0, u, bc, J=Gain, \
		solver_parameters={"newton_solver":{"linear_solver": "lu", "relative_tolerance": 1e-3} }, \
		form_compiler_parameters={"cpp_optimize": True, "representation": "uflacs", "quadrature_degree": 2}  )
	file << (u, float(step)/nsteps)
