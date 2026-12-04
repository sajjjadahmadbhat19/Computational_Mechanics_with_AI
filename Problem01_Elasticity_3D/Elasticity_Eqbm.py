

# import all packages from fenics into cache
from dolfin import *
from ufl import indices, replace
# geometry is a 3D box, looks like a beam, with 15x15x75 elements in x,y,z
xlength=40.0 #in mm
ylength=20.0 #in mm
zlength=20.0 #in mm
mesh = BoxMesh(Point(0, 0, 0), Point(xlength, ylength, zlength), 50, 10, 10)
# vector space with polynomial degree 1 for displacement field
V = VectorFunctionSpace(mesh, 'CG', 1)
# element surfaces, facets are 2D surface boundaries for 3D elements (cells)
# or they are 1D line boundaries for 2D elements (cells)
# or they are the edges of 1D elements (cells)
cells = MeshFunction('size_t', mesh,3)
facets = MeshFunction('size_t', mesh,2)
dA = Measure('ds', domain=mesh, subdomain_data=facets)
dV = Measure('dx', domain=mesh, subdomain_data=cells)

# from the domain V find the domains on the surface for clamping and loading
left = CompiledSubDomain('near(x[0], 0) && on_boundary')
right = CompiledSubDomain('near(x[0], length) && on_boundary', length=xlength)
# marking the parts of the surface
facets.set_all(0)
# by integrating dA(1) means a surface integral over the domain 'right'
right.mark(facets, 1)
# traction vector
tr = Expression(('A+ B*x[1] + C*x[2]','0.0','0.0'), A=2.0, B=0.5, C=0.5, degree=1) #in MPa 

# a zero for the left clamped in the wall
null = Constant((0.0,0.0,0.0))
# stating the Dirichlet boundary values, which will be applied after the assembly
bc = [DirichletBC(V, null, left)]
'''
bc = []
bc.append( DirichletBC(V, null, left) )
'''
# definition for the variational formulation, Galerkin method
u = TrialFunction(V)
del_u = TestFunction(V)

# material parameters of an AISI steel
nu = 0.3
E = 210000.0 #in MPa
G = E/(2.0*(1.0+nu))
# Lame parameters
la = 2.0*G*nu / (1.0 - 2.0*nu)
mu = G
# Kronecker delta in 3D
delta = Identity(3)
i,j,k = indices(3)
# strain tensor
eps = as_tensor(1.0/2.0*(u[i].dx(j)+u[j].dx(i)) , (i,j))
# Cauchy stress tensor
sigma = as_tensor(la*eps[k,k]*delta[i,j]+2.0*mu*eps[i,j] , (i,j))
# Variational form
a = sigma[i,j]*del_u[i].dx(j)*dV 
L = tr[i]*del_u[i]*dA(1)
disp = Function(V)
solve(a == L, disp, bcs=bc, solver_parameters={'linear_solver': 'cg'})
# write out
file_ = File('results/CR01/elastostatics.pvd')
file_ << disp

# stresses: evaluate sigma with the computed displacement instead of the trial function
sigma_h = replace(sigma, {u: disp})
# CG1 displacement gives a constant stress in each cell, hence DG0
S = FunctionSpace(mesh, 'DG', 0)
components = {'sigma_xx': (0,0), 'sigma_yy': (1,1), 'sigma_zz': (2,2),
              'sigma_xy': (0,1), 'sigma_yz': (1,2), 'sigma_xz': (0,2)}
# DG0 has one value per cell, collect the dof numbers in cell order (serial run)
cell_dofs = [S.dofmap().cell_dofs(c)[0] for c in range(mesh.num_cells())]

def data_array(values, extra, kind='Float64'):
    text = ' '.join(str(v) for v in values)
    return '<DataArray type="%s" %s format="ascii">%s</DataArray>\n' % (kind, extra, text)

# write displacement and all six stress components into one vtu file
with open('results/CR01/results.vtu', 'w') as f:
    f.write('<VTKFile type="UnstructuredGrid" version="0.1">\n<UnstructuredGrid>\n')
    f.write('<Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (mesh.num_vertices(), mesh.num_cells()))
    f.write('<Points>\n' + data_array(mesh.coordinates().ravel(), 'NumberOfComponents="3"') + '</Points>\n')
    f.write('<Cells>\n' + data_array(mesh.cells().ravel(), 'Name="connectivity"', 'Int64'))
    f.write(data_array(range(4, 4*mesh.num_cells()+1, 4), 'Name="offsets"', 'Int64'))
    f.write(data_array([10]*mesh.num_cells(), 'Name="types"', 'UInt8') + '</Cells>\n') # 10 = tetrahedron
    # displacement at the nodes, returned as all x, then all y, then all z
    u_nodes = disp.compute_vertex_values(mesh).reshape(3, -1).T
    f.write('<PointData>\n' + data_array(u_nodes.ravel(), 'Name="Displacement" NumberOfComponents="3"') + '</PointData>\n')
    f.write('<CellData>\n')
    for name, index in components.items():
        values = project(sigma_h[index], S).vector().get_local()[cell_dofs]
        f.write(data_array(values, 'Name="%s"' % name))
    f.write('</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')

# get the value of deflection on the tip
# print( 'tip deflection reads', disp(xlength,ylength/2.0,zlength/2.0))
