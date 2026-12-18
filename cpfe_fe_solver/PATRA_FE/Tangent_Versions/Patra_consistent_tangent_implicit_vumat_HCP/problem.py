"""BOUNDARY VALUE PROBLEM FILE. Edit this for each new problem, then: python problem.py
Example: necking of a square bar in tension (1/8 model, symmetry on x,y,z = 0)."""
import numpy as np
from mesh import box_mesh, nodes_on
from material import umat_j2, J2_STATEV0, umat_neohooke
from material_cpfe import cpfe_material
from material_dd import dd_material
from material_dd_bcc import dd_bcc_material
from material_dd_hcp import hcp_material, mg_props
from material_dd_hcp_implicit import hcp_implicit_material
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

# material: (umat, constants, initial state). Choose here.
MATERIAL = "mg_c"                              # HCP Mg, implicit vumat + C++ tangent: "mg_c" (c axis along z) | "mg_a" (a axis along z)
                                               # others: "mg_c_be" | "mg_a_be" | "cpfe" | "dd" | "ta" | "j2" | "neohooke"

# Tangent of the implicit HCP materials ("mg_c", "mg_a"), computed inside
# vumat_dd_crystal_plasticity_hcp_implicit.py (vumat(..., tangent=True)):
#   "cpp"        the approximate tangent of DDCPHCPStressUpdate.C: one material call per Gauss
#                point, about 5-6 times faster than the numerical one
#   "numerical"  the solver perturbs F (consistent, slow)
TANGENT = "cpp"

materials = dict(
    j2=(umat_j2,
        dict(E=206900.0, nu=0.29, sy0=450.0, H=129.0, Q=265.0, b=16.93),
        J2_STATEV0),
    neohooke=(umat_neohooke, dict(E=206900.0, nu=0.29), np.zeros(1)),
    # copper single crystal. Euler angles 0,0,0 put <100> along the bar, which
    # is what allows the 1/8 model; other orientations need the full bar.
    # copper single crystal, dislocation-density model (mm, N, s, MPa, K). Same orientation
    # remark as for cpfe. Constants as in exp_quasistatic_tension_driver_C3D8_1elem.py.
    dd=dd_material(dict(C11=168400.0, C12=121400.0, C44=75400.0,
                        psi=0.0, theta=0.0, phi=0.0,
                        G=4.15e4, b=2.56e-7,
                        rho_mob0=5.0e5, rho_imm0=5.0e5, rho_min=1.0e2,
                        alpha=0.2, A_self=1.0, A_lat=0.1,
                        tau0=0.0, k_HP=0.0, d_grain=10.0,
                        gdot0=4.0e6, c_dF=0.25, temp=300.0, k_B=1.3806503e-20,
                        p=0.35, q=1.3, s_t=38.0, gdot_floor=1.0e-18,
                        k_bs1=1100.0, k_bs2=1000.0,
                        k_mul=0.13, k_trap=0.12, k_ann=2.0, R_c=1.536e-6, k_dyn=40.0,
                        h_lat=0.0)),
    # tantalum (BCC, 24 systems) dislocation-density model, 298 K (mm, N, s, MPa, K).
    # Constants of rho-CP bcc_props.in. Euler angles 0,0,0 put <100> along the bar.
    ta=dd_bcc_material(dict(C11=268200.0, C12=159600.0, C44=87100.0,
                            dC11_dT=24.0, dC12_dT=11.0, dC44_dT=15.0,
                            psi=0.0, theta=0.0, phi=0.0,
                            G=87100.0, dG_dT=15.0, b=2.8622e-7,
                            rho_mob0=1.5e5, rho_imm0=1.5e5, rho_min=1.0e2,
                            alpha=0.3, A_self=1.0, A_lat=0.1,
                            tau0=24.0, k_HP=0.0, d_grain=55.0,
                            gdot0=1.73e7, c_dF=0.2, temp=298.0, k_B=1.3806503e-20,
                            p=0.28, q=1.38, s_t=386.0, gdot_floor=1.0e-18,
                            k_bs1=0.0, k_bs2=0.0,
                            k_mul=0.05, k_trap=0.045, k_ann=2.0, R_c=1.488e-6, k_dyn=20.0,
                            h_lat=0.0)),
    # magnesium (HCP, 18 slip + 6 twin systems), dislocation density + tensile twinning, 300 K
    # (mm, N, s, MPa, K). Constants of rho-CP Mg_props.in are in material_dd_hcp.mg_props();
    # override any of them here, e.g. mg_props(0, 0, 0, tau_twin=3.0, temp=350.0).
    # The bar axis is z: Euler angles (0,0,0) put the c axis along z (tension along c: twinning),
    # (90,90,0) puts the a axis along z (slip). Whether the 1/8 model (symmetry planes) is
    # right depends on the orientation: c along z is symmetric, other orientations need the
    # full bar.
    # mg_c, mg_a: the IMPLICIT vumat (vumat_dd_crystal_plasticity_hcp_implicit.py, Newton-Raphson
    # update of DDCPHCPStressUpdate.C), linked by material_dd_hcp_implicit.py.
    mg_c=hcp_implicit_material(mg_props(0.0, 0.0, 0.0, tangent=TANGENT)),
    mg_a=hcp_implicit_material(mg_props(90.0, 90.0, 0.0, tangent=TANGENT)),
    # mg_c_be, mg_a_be: the earlier backward-Euler material (material_dd_hcp.py), numerical tangent only.
    mg_c_be=hcp_material(mg_props(0.0, 0.0, 0.0)),
    mg_a_be=hcp_material(mg_props(90.0, 90.0, 0.0)),
    cpfe=cpfe_material(dict(C11=168400.0, C12=121400.0, C44=75400.0,
                            psi=0.0, theta=0.0, phi=0.0,
                            g0=1.0e-3, am=0.012, s0=16.0,
                            h0=180.0, s_sat=148.0, ah=2.25, A00=1.0, A01=1.4)))

# CPFE and DD (FCC "dd", BCC "ta") are rate dependent, so time is physical: 20 % in 200 s is 1e-3 1/s.
# For the rate-independent materials time is only a load parameter.
# DD: the densities are updated explicitly, so the error is first order in dt
# (about 2 % in stress at dt = 0.5 s, 0.5 % at 0.1 s, against the explicit vumat).
# The material also cuts dt itself when a density changes by more than 25 % in an increment.
# mg_c / mg_a (implicit vumat) split an increment internally when Newton fails; the solver
# cuts dt only if that is exhausted. Each call is slow (24 systems, one point at a time).
if MATERIAL == "cpfe":
    T, dt0, dtmax = 200.0, 1.0, 2.0
elif MATERIAL in ("dd", "ta", "mg_c", "mg_a", "mg_c_be", "mg_a_be"):
    T, dt0, dtmax = 200.0, 1.0, 0.5
else:
    T, dt0, dtmax = 1.0, 0.02, 0.05

problem = Problem(
    coords=coords, elems=elems, materials=[materials[MATERIAL]],
    disp_bcs=[(x0, 0, 0.0), (y0, 1, 0.0), (bottom, 2, 0.0),
              (top, 2, 0.8)],                  # value reached at t = t_end
    point_loads=[],                            # e.g. (top, 2, force_per_node)
    t_end=T, dt=dt0, dt_max=dtmax,
    max_iter=25,                               # the approximate (C++) tangent converges linearly, so allow more iterations than the default 12
    vtk=MATERIAL)

if __name__ == "__main__":
    history = solve(problem)
    data = [(h["u"][top, 2].mean(), h["reaction"][top, 2].sum()) for h in history]
    np.savetxt(f"force_displacement_{MATERIAL}.csv", data, delimiter=",", header="u,force", comments="")
