"""BOUNDARY VALUE PROBLEM FILE. Edit this for each new problem, then: python problem.py
Example: necking of a square bar in tension (1/8 model, symmetry on x,y,z = 0)."""
import numpy as np
from mesh import box_mesh, nodes_on
from material import umat_j2, J2_STATEV0, umat_neohooke
from material_cpfe import cpfe_material
from solver import Problem, solve

# geometry and mesh
W, L = 1.0, 1.0
coords, elems = box_mesh(W, W, L, 1, 1, 1)
# 2 % narrowing at mid-length (z = 0) so that the neck forms there
#shrink = 1 - 0.02*np.cos(0.5*np.pi*coords[:, 2]/L)
#coords[:, 0] *= shrink; coords[:, 1] *= shrink
x0 = np.where(np.isclose(coords[:, 0], 0))[0]
y0 = np.where(np.isclose(coords[:, 1], 0))[0]
bottom = nodes_on(coords, 2, 0.0); top = nodes_on(coords, 2, L)

# material: (umat, constants, initial state). Choose here.
MATERIAL = "cpfe"                              # "cpfe" | "j2" | "neohooke"

materials = dict(
    j2=(umat_j2,
        dict(E=206900.0, nu=0.29, sy0=450.0, H=129.0, Q=265.0, b=16.93),
        J2_STATEV0),
    neohooke=(umat_neohooke, dict(E=206900.0, nu=0.29), np.zeros(1)),
    # copper single crystal. Euler angles 0,0,0 put <100> along the bar, which
    # is what allows the 1/8 model; other orientations need the full bar.
    cpfe=cpfe_material(dict(C11=168400.0, C12=121400.0, C44=75400.0,
                            psi=0.0, theta=0.0, phi=0.0,
                            g0=1.0e-3, am=0.012, s0=16.0,
                            h0=180.0, s_sat=148.0, ah=2.25, A00=1.0, A01=1.4),
                       tangent="exact"))        # "exact" | "prisms" | "numerical"

# CPFE is rate dependent, so time is physical: 20 % in 200 s is 1e-3 1/s.
# For the rate-independent materials time is only a load parameter.
T, dt0, dtmax = (200.0, 1.0, 2.0) if MATERIAL == "cpfe" else (1.0, 0.02, 0.05)

problem = Problem(
    coords=coords, elems=elems, materials=[materials[MATERIAL]],
    disp_bcs=[(x0, 0, 0.0), (y0, 1, 0.0), (bottom, 2, 0.0),
              (top, 2, 1.0)],                  # value reached at t = t_end
    point_loads=[],                            # e.g. (top, 2, force_per_node)
    t_end=T, dt=dt0, dt_max=dtmax,
    vtk=MATERIAL)

if __name__ == "__main__":
    history = solve(problem)
    data = [(h["u"][top, 2].mean(), h["reaction"][top, 2].sum()) for h in history]
    np.savetxt(f"force_displacement_{MATERIAL}.csv", data, delimiter=",", header="u,force", comments="")
