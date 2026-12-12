"""
Problem file: quasi-static uniaxial tension of ONE C3D8 element.
All the FE machinery is in explicit_solver.py.
"""

import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import explicit_solver as fe

# =====================================================================
# CASE
# =====================================================================
# Rate-dependent plasticity: T and strain rate must be the physical ones.
# `rho` is a numerical (mass-scaled) density; check KE/IE at the end.
CASE = "crystal_cu"        # "crystal_cu" | "neo_hookean"
GRIP = "uniaxial"          # "uniaxial" | "clamped"

CASES = {
    "neo_hookean": dict(                       # SI units
        material="vumat_neo_hookean",
        props={"E": 1.0e6, "nu": 0.30},
        rho=1000.0, rho_real=1000.0,
        geom=dict(L=1.0, H=0.2, W=0.2, nx=1, ny=1, nz=1),
        load=dict(kind="smoothstep", strain_max=0.20, T=1.0),
        xi=0.02,
    ),
    "crystal_cu": dict(                        # mm, N, s, MPa
        material="vumat_crystal_plasticity",
        props=dict(C11=168400.0, C12=121400.0, C44=75400.0,
                   psi=0.0, theta=0.0, phi=0.0,
                   g0=1.0e-3, am=0.012, s0=16.0,
                   h0=180.0, s_sat=148.0, ah=2.25, A00=1.0, A01=1.4),
        rho=4.0e4, rho_real=8.96e-9,
        geom=dict(L=1.0, H=1.0, W=1.0, nx=1, ny=1, nz=1),
        load=dict(kind="constant_rate", strain_max=1.00,
                  strain_rate=1.0e-3, t_ramp=5.0),
        xi=0.0,
    ),
}

DT_MAX = 0.004             # limit of the explicit slip update


def main():
    case = CASES[CASE]
    mat = importlib.import_module(case["material"])
    g, load = case["geom"], case["load"]
    L, H, W = g["L"], g["H"], g["W"]
    area = H * W
    U_max = load["strain_max"] * L

    if load["kind"] == "smoothstep":
        T = load["T"]
        U = fe.smoothstep(U_max, T)
    elif load["kind"] == "constant_rate":
        v = load["strain_rate"] * L
        T = U_max / v + 0.5 * load["t_ramp"]
        U = fe.constant_rate(v, load["t_ramp"], T)
    else:
        raise ValueError("unknown load kind")

    nodes, cells = fe.box_mesh(**g)
    left, right = fe.nodes_on(nodes, 0, 0.0), fe.nodes_on(nodes, 0, L)

    if GRIP == "uniaxial":
        bcs = [fe.BC(left, 0),
               fe.BC(fe.nodes_on(nodes, 1, 0.0), 1),
               fe.BC(fe.nodes_on(nodes, 2, 0.0), 2)]
    elif GRIP == "clamped":
        bcs = [fe.BC(left, 0), fe.BC(left, 1), fe.BC(left, 2),
               fe.BC(right, 1), fe.BC(right, 2)]
    else:
        raise ValueError("GRIP must be 'uniaxial' or 'clamped'")
    bcs.append(fe.BC(right, 0, U, name="grip"))

    model = fe.Model(nodes, cells,
                     [fe.Section(mat, case["props"], case["rho"])], bcs)

    # damping as a fraction of critical on the first axial mode
    c_d = model.wave_speed.max()
    alpha = 2.0 * case["xi"] * np.pi * c_d / L
    dt, nsteps = fe.time_step(model, T, dt_max=DT_MAX)

    print("Case              :", CASE, "/", mat.MATERIAL_NAME)
    print("Mesh              : %d element(s), %d nodes" % (model.ncell, model.nnode))
    print("Wave speed        :", c_d)
    print("Time step / steps :", dt, "/", nsteps)
    print("Load time T       :", T)
    print("Mass scale        : %.3g" % (case["rho"] / case["rho_real"]))
    print("T / (L/c)         :", T * c_d / L)

    history = fe.solve(model, T, dt_max=DT_MAX, alpha=alpha,
                       xdmf="3D_Quasistatic_Tension.xdmf")

    # ---- post-processing -------------------------------------------------
    has_ana = GRIP == "uniaxial" and hasattr(mat, "analytical_uniaxial")
    props = model.points[0].section.props
    rows = []
    for h in history:
        u = h["displacement"]["grip"]
        R = h["reaction"]["grip"]
        ana = (mat.analytical_uniaxial(props, 1.0 + u / L)
               if has_ana else (np.nan, np.nan))
        rows.append([h["t"], u, u / L, R, R / area, ana[0], h["KE"], h["IE"],
                     h["cauchy"][0, 0], ana[1], h["Wp"]])
    hist = np.array(rows)
    np.savetxt("tension_history.csv", hist, delimiter=",", comments="",
               header="t,U,strain,reaction_force,eng_stress_num,"
                      "eng_stress_analytical,KE,IE,cauchy_xx_num,"
                      "cauchy_xx_analytical,dissipated_energy")

    mask = hist[:, 7] > 0.01 * hist[:, 7].max()
    last = history[-1]
    print("Max KE/IE         : %.3e  (want < 1e-2)" % (hist[mask, 6] / hist[mask, 7]).max())
    print("Energy balance    : (W_ext - IE - KE)/W_ext = %.2e"
          % ((last["W_ext"] - last["IE"] - last["KE"]) / last["W_ext"]))
    if has_ana:
        m = hist[:, 4] > 0.0
        print("Max rel. error P_xx: %.3e"
              % (np.abs(hist[m, 4] - hist[m, 5]) / hist[m, 5]).max())
    print("Final strain %.4f, final stress %.4e" % (hist[-1, 2], hist[-1, 4]))

    sunit, sfac = ("kPa", 1.0e3) if CASE == "neo_hookean" else ("MPa", 1.0)
    eps = hist[:, 2]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for a, col, label, title in ((ax[0], 4, r"$P_{xx}$", "Engineering stress-strain"),
                                 (ax[1], 8, r"$\sigma_{xx}$", "True stress")):
        a.plot(eps, hist[:, col] / sfac, "o", ms=4, mfc="none", label="Simulation")
        if has_ana:
            a.plot(eps, hist[:, 5 if col == 4 else 9] / sfac, "k-", label="Analytical")
        a.set_ylabel("%s  [%s]" % (label, sunit))
        a.set_title(title)
    ax[2].plot(eps, hist[:, 7], "-", label="Internal (total)")
    ax[2].plot(eps, hist[:, 10], "--", label="Dissipated (plasticity)")
    ax[2].plot(eps, hist[:, 6], ":", label="Kinetic")
    ax[2].set_ylabel("Energy  [model units]")
    ax[2].set_title("Energy partition")
    for a in ax:
        a.set_xlabel("Engineering strain  [-]")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig("stress_strain.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
