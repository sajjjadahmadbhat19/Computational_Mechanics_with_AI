"""BOUNDARY VALUE PROBLEM FILE. Edit this for each new problem, then: python problem.py
Example: necking of a square bar in tension (1/8 model, symmetry on x,y,z = 0)."""
import numpy as np
from mesh import box_mesh, nodes_on
from material import umat_j2, J2_STATEV0
from solver import Problem, solve

# geometry and mesh
W, L = 1.0, 4.0
coords, elems = box_mesh(W, W, L, 3, 3, 10)
# 2 % narrowing at mid-length (z = 0) so that the neck forms there
shrink = 1 - 0.02*np.cos(0.5*np.pi*coords[:, 2]/L)
coords[:, 0] *= shrink; coords[:, 1] *= shrink
x0 = np.where(np.isclose(coords[:, 0], 0))[0]
y0 = np.where(np.isclose(coords[:, 1], 0))[0]
bottom = nodes_on(coords, 2, 0.0); top = nodes_on(coords, 2, L)

# material: (umat, constants, initial state)
steel = (umat_j2,
         dict(E=206900.0, nu=0.29, sy0=450.0, H=129.0, Q=265.0, b=16.93),
         J2_STATEV0)

problem = Problem(
    coords=coords, elems=elems, materials=[steel],
    disp_bcs=[(x0, 0, 0.0), (y0, 1, 0.0), (bottom, 2, 0.0),
              (top, 2, 0.8)],                  # value reached at t = t_end
    point_loads=[],                            # e.g. (top, 2, force_per_node)
    t_end=1.0, dt=0.02, dt_max=0.05,
    fbar=True, vtk="bar")

if __name__ == "__main__":
    history = solve(problem)
    data = [(h["u"][top, 2].mean(), h["reaction"][top, 2].sum()) for h in history]
    np.savetxt("force_displacement.csv", data, delimiter=",", header="u,force", comments="")
