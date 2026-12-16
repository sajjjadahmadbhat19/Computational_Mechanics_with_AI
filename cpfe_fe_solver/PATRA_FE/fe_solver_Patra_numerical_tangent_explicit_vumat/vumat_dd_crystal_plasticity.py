"""
vumat_dd_crystal_plasticity.py  -  finite-strain, dislocation-density (DD) based
crystal plasticity for FCC single crystals
================================================================================

Port of the DD model in vumat_DD_COPPER_THEFINALONE_CLEANED.for, cast in the
material contract of the explicit driver (same interface as
vumat_crystal_plasticity.py). Every material constant comes in through props;
nothing is hard coded.

Update order (identical to the Fortran; 0 = previous step, 1 = this step)
    Fp1    = (I + dt sum_a gdot0_a s_a (x) n_a) / det^(1/3) . Fp0
    Fe     = F Fp1^-1 ,  S = C : (Fe^T Fe - I)/2 ,  sigma = Fe S Fe^T / det Fe
    tau_a  = s_a . S . n_a
    rho_a  = rho_m0_a + rho_i0_a

  back stress        B1 = B0 + dt |gdot0| ( k_bs1 alpha G b sqrt(rho_a) sgn(tau - B0)
                                            - k_bs2 B0 )
  slip resistance    S_a = tau0 + k_HP/sqrt(d_grain)
                           + alpha G b sqrt( sum_b A_ab rho_b )        (old rho)
  flow rule          te = tau - B1
        |te| >  S :  gdot1 = gdot0_ref exp( -dF/(kB T) <1 - x^p>^q ) sgn(te),
                     x = (|te| - S)/s_t ,   dF = c_dF G b^3
        |te| <= S :  gdot1 = gdot_floor
  densities (new rate, old densities), L_a = sqrt( sum_b H_ab rho_b )
        rho_m1 = rho_m0 + dt |gdot1| ( (k_mul - k_trap) L_a - k_ann R_c rho_m0 ) / b
        rho_i1 = rho_i0 + dt |gdot1| ( k_trap L_a / b - k_dyn rho_i0 )
        both floored at rho_min

  <.>^q is sign preserving, as the Fortran power() function: for x > 1
  (overstress beyond s_t) the exponent changes sign and the rate exceeds the
  reference rate without bound. A run that gets there stops with an error.

  A_ab = A_self (a = b), A_lat (a != b);  H_ab = 1 (a = b), h_lat (a != b).
  h_lat = 0 is the Fortran (identity H).

Differences from the Fortran
  * Cauchy stress is returned in the global frame (no R^T sigma R)
  * energies are per unit REFERENCE volume
  * back stress 2 (always zero there) and the relative spin are not stored
  * the barrier strength p0 (= 1) is absorbed into A_self, A_lat
  * constants are double precision (Fortran literals without D are single)
  * initialisation is done by initial_state()

Units: any consistent set. G, stresses and C_ij in the stress unit; b, R_c,
d_grain in the length unit; densities in 1/length^2; k_B in
stress*length^3/K (mm-N-s: 1.3806503e-20 N mm/K).

State variables (88): see STATE_NAMES.
"""

import numpy as np

MATERIAL_NAME = "Dislocation-density based finite-strain crystal plasticity (FCC, explicit)"

PROPS_NAMES = (
    "C11", "C12", "C44",                 # cubic elastic constants
    "psi", "theta", "phi",               # initial Euler angles [deg]
    "G", "b",                            # shear modulus (DD terms), Burgers vector
    "rho_mob0", "rho_imm0", "rho_min",   # initial mobile / immobile density, floor
    "alpha", "A_self", "A_lat",          # Taylor coefficient, interaction matrix
    "tau0", "k_HP", "d_grain",           # lattice friction, Hall-Petch coeff, grain size
    "gdot0", "c_dF", "temp", "k_B",      # ref. slip rate, dF = c_dF G b^3, T, Boltzmann
    "p", "q", "s_t",                     # barrier shape exponents, obstacle strength
    "gdot_floor",                        # rate below the threshold
    "k_bs1", "k_bs2",                    # back stress generation / recovery
    "k_mul", "k_trap",                   # multiplication, trapping (mobile -> immobile)
    "k_ann", "R_c",                      # annihilation constant, capture radius
    "k_dyn",                             # immobile dynamic recovery
    "h_lat",                             # latent term in the mean-free-path sum
)

NSLIP = 12

# ---- state layout ----------------------------------------------------
I_PSI = slice(0, 3)
I_FP = slice(3, 12)
I_GDOT = slice(12, 24)
I_GACC = slice(24, 36)
I_TAUC = slice(36, 48)
I_BACK = slice(48, 60)
I_RHOM = slice(60, 72)
I_RHOI = slice(72, 84)
I_PEEQ = 84
I_WP = 85
I_RHOM_TOT = 86
I_RHOI_TOT = 87

STATE_NAMES = (
    ("psi1", "psi2", "psi3")
    + tuple("Fp_%d%d" % (i, j) for i in (1, 2, 3) for j in (1, 2, 3))
    + tuple("%s_%d" % (nm, m)
            for nm in ("gdot", "gacc", "tauc", "back", "rhom", "rhoi")
            for m in range(1, NSLIP + 1))
    + ("PEEQ", "Wp", "rhom_total", "rhoi_total")
)
NSTATEV = len(STATE_NAMES)
assert NSTATEV == 88

STATE_OUTPUT = ("PEEQ", "Wp", "rhom_total", "rhoi_total")

# ---- FCC slip systems, Fortran order (def_Slip_Sys) --------------------
# 3 directions per {111} plane, planes in the order (111) (1-1-1) (-1-11) (-11-1)
_NORMALS = np.array([[1, 1, 1]] * 3 + [[1, -1, -1]] * 3
                    + [[-1, -1, 1]] * 3 + [[-1, 1, -1]] * 3, dtype=float)
_DIRS = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0],
                  [0, -1, 1], [-1, 0, -1], [1, 1, 0],
                  [0, -1, -1], [1, 0, 1], [-1, 1, 0],
                  [0, 1, 1], [1, 0, -1], [-1, -1, 0]], dtype=float)
XM_XTAL = _NORMALS / np.linalg.norm(_NORMALS, axis=1, keepdims=True)   # plane normals
XS_XTAL = _DIRS / np.linalg.norm(_DIRS, axis=1, keepdims=True)         # slip directions
assert np.allclose(np.sum(XM_XTAL * XS_XTAL, axis=1), 0.0)             # s . n = 0


# ---------------------------------------------------------------------
# helpers (all vectorised over the integration points)
# ---------------------------------------------------------------------
def direction_cosines(psi):
    """calc_Dir_Cos. psi: (n,3) [rad] -> g: (n,3,3). Lab = g . crystal."""
    s1, s2, s3 = np.sin(psi[:, 0]), np.sin(psi[:, 1]), np.sin(psi[:, 2])
    c1, c2, c3 = np.cos(psi[:, 0]), np.cos(psi[:, 1]), np.cos(psi[:, 2])
    g = np.empty((psi.shape[0], 3, 3))
    g[:, 0, 0] = c1 * c3 - s1 * s3 * c2
    g[:, 0, 1] = s1 * c3 + c1 * s3 * c2
    g[:, 0, 2] = s3 * s2
    g[:, 1, 0] = -c1 * s3 - s1 * c3 * c2
    g[:, 1, 1] = -s1 * s3 + c1 * c3 * c2
    g[:, 1, 2] = c3 * s2
    g[:, 2, 0] = s1 * s2
    g[:, 2, 1] = -c1 * s2
    g[:, 2, 2] = c2
    return g


def elastic_tensor(C11, C12, C44):
    """calc_4th_C: cubic stiffness in the crystal basis."""
    d = np.eye(3)
    C = (C12 * np.einsum("ij,kl->ijkl", d, d)
         + C44 * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,kj->ijkl", d, d)))
    for i in range(3):
        C[i, i, i, i] = C11
    return C


def slip_matrix(diag, off):
    """12x12 matrix with `diag` on the diagonal and `off` elsewhere."""
    M = np.full((NSLIP, NSLIP), float(off))
    np.fill_diagonal(M, diag)
    return M


def initial_state(nblock, props):
    """Reference configuration: Fp = I, no slip, no back stress, initial
    densities and orientation from props."""
    p = dict(zip(PROPS_NAMES, props))
    st = np.zeros((nblock, NSTATEV))
    st[:, 0] = np.radians(p["psi"])
    st[:, 1] = np.radians(p["theta"])
    st[:, 2] = np.radians(p["phi"])
    st[:, I_FP] = np.eye(3).ravel()
    st[:, I_RHOM] = p["rho_mob0"]
    st[:, I_RHOI] = p["rho_imm0"]
    st[:, I_RHOM_TOT] = NSLIP * p["rho_mob0"]
    st[:, I_RHOI_TOT] = NSLIP * p["rho_imm0"]
    rho = st[:, I_RHOM] + st[:, I_RHOI]
    st[:, I_TAUC] = slip_resistance(rho, p)
    return st


def set_orientation(state, euler_deg):
    """Per-point orientation (polycrystal). euler_deg: (n,3) or (3,) [deg]."""
    state[:, I_PSI] = np.radians(np.asarray(euler_deg, dtype=float))
    return state


# ---------------------------------------------------------------------
# constitutive laws, each (n,12) -> (n,12)
# ---------------------------------------------------------------------
def slip_resistance(rho, p):
    """Taylor law with latent interaction. rho = mobile + immobile."""
    A = slip_matrix(p["A_self"], p["A_lat"])
    return (p["tau0"] + p["k_HP"] / np.sqrt(p["d_grain"])
            + p["alpha"] * p["G"] * p["b"] * np.sqrt(rho @ A.T))


def update_back_stress(B0, tau, gd0, rho, dt, p):
    """Armstrong-Frederick type, saturation k_bs1/k_bs2 * Taylor stress."""
    h = p["k_bs1"] * p["alpha"] * p["G"] * p["b"] * np.sqrt(rho)
    sgn = np.where(tau - B0 >= 0.0, 1.0, -1.0)
    return B0 + dt * (h * sgn - p["k_bs2"] * B0) * np.abs(gd0)


def slip_rate(tau_eff, S, p):
    """Thermally activated glide over obstacles (Kocks form)."""
    over = np.abs(tau_eff) - S
    active = over > 0.0
    x = np.where(active, over, 0.0) / p["s_t"]
    inner = 1.0 - x ** p["p"]
    shape = np.sign(inner) * np.abs(inner) ** p["q"]
    barrier = p["c_dF"] * p["G"] * p["b"] ** 3 / (p["k_B"] * p["temp"])
    rate = p["gdot0"] * np.exp(-barrier * shape) * np.where(tau_eff >= 0.0, 1.0, -1.0)
    return np.where(active, rate, p["gdot_floor"])


def update_densities(rho_m, rho_i, gd, dt, p):
    """Forward Euler on the mobile and immobile densities."""
    H = slip_matrix(1.0, p["h_lat"])
    L = np.sqrt((rho_m + rho_i) @ H.T)          # inverse mean free path
    b = p["b"]
    drm = (p["k_mul"] * L / b - p["k_ann"] * p["R_c"] * rho_m / b
           - p["k_trap"] * L / b) * np.abs(gd)
    dri = (p["k_trap"] * L / b - p["k_dyn"] * rho_i) * np.abs(gd)
    return (np.maximum(rho_m + drm * dt, p["rho_min"]),
            np.maximum(rho_i + dri * dt, p["rho_min"]))


# ---------------------------------------------------------------------
# the material routine
# ---------------------------------------------------------------------
def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old):
    p = dict(zip(PROPS_NAMES, props))
    n = F_new.shape[0]
    I = np.eye(3)

    # ---- unpack history at t - dt -----------------------------------
    psi = state_old[:, I_PSI]
    Fp0 = state_old[:, I_FP].reshape(n, 3, 3)
    gd0 = state_old[:, I_GDOT]
    gacc0 = state_old[:, I_GACC]
    B0 = state_old[:, I_BACK]
    rho_m0 = state_old[:, I_RHOM]
    rho_i0 = state_old[:, I_RHOI]
    peeq0 = state_old[:, I_PEEQ]
    Wp0 = state_old[:, I_WP]

    # ---- crystal geometry in the lab frame --------------------------
    g = direction_cosines(psi)                           # (n,3,3)
    xs = np.einsum("cij,mj->cmi", g, XS_XTAL)            # slip directions (n,12,3)
    xm = np.einsum("cij,mj->cmi", g, XM_XTAL)            # plane normals   (n,12,3)
    C0 = elastic_tensor(p["C11"], p["C12"], p["C44"])

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):

        # ---- plastic flow with the previous slip rates -> Fp --------
        Lp = np.einsum("cm,cmi,cmj->cij", gd0, xs, xm)
        dFp = I + dt * Lp
        dFp = dFp / (np.linalg.det(dFp) ** (1.0 / 3.0))[:, None, None]
        Fp1 = dFp @ Fp0

        # ---- elastic response ---------------------------------------
        Fe = F_new @ np.linalg.inv(Fp1)
        E = 0.5 * (np.swapaxes(Fe, 1, 2) @ Fe - I)
        # S = C:E with C rotated to the lab frame, done as g C0:(g^T E g) g^T
        Ec = np.swapaxes(g, 1, 2) @ E @ g
        Sc = np.einsum("ijkl,ckl->cij", C0, Ec)
        S = g @ Sc @ np.swapaxes(g, 1, 2)                # 2nd PK
        detFe = np.linalg.det(Fe)
        sigma = Fe @ S @ np.swapaxes(Fe, 1, 2) / detFe[:, None, None]

        # ---- resolved shear stress ----------------------------------
        tau = np.einsum("cmj,cji,cmi->cm", xs, S, xm)

        # ---- back stress (old rate, new tau) and threshold (old rho) -
        rho0 = rho_m0 + rho_i0
        B1 = update_back_stress(B0, tau, gd0, rho0, dt, p)
        tc1 = slip_resistance(rho0, p)

        # ---- new slip rates, then densities with the new rates ------
        gd1 = slip_rate(tau - B1, tc1, p)
        rho_m1, rho_i1 = update_densities(rho_m0, rho_i0, gd1, dt, p)

    bad = ~(np.isfinite(gd1).all(axis=1) & np.isfinite(sigma).all(axis=(1, 2))
            & np.isfinite(rho_m1).all(axis=1) & np.isfinite(rho_i1).all(axis=1))
    if np.any(bad):
        raise RuntimeError("Non-finite slip rate/stress at t=%g (element %d): "
                           "dt too large for the explicit update?"
                           % (t, int(np.flatnonzero(bad)[0])))

    # ---- dissipation, PEEQ, accumulated slip --------------------------
    dWp = np.sum(np.abs(tau * gd1 * dt), axis=1)
    dev = sigma - (np.trace(sigma, axis1=1, axis2=2) / 3.0)[:, None, None] * I
    vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
    dpeeq = np.divide(dWp, vm, out=np.zeros(n), where=vm > 1.0e-16)
    dpeeq = np.where(vm > 1.0e-16, dpeeq, dWp)      # Fortran fallback
    gacc1 = gacc0 + np.abs(gd1) * dt

    # ---- total internal energy per unit reference volume --------------
    def first_piola(F, sig):
        return np.linalg.det(F)[:, None, None] * (
            sig @ np.swapaxes(np.linalg.inv(F), 1, 2))

    P_old = first_piola(F_old, stress_old)
    P_new = first_piola(F_new, sigma)
    energy_new = energy_old + 0.5 * np.sum((P_old + P_new) * (F_new - F_old),
                                           axis=(1, 2))

    # ---- pack state at t ----------------------------------------------
    state_new = np.empty_like(state_old)
    state_new[:, I_PSI] = psi
    state_new[:, I_FP] = Fp1.reshape(n, 9)
    state_new[:, I_GDOT] = gd1
    state_new[:, I_GACC] = gacc1
    state_new[:, I_TAUC] = tc1
    state_new[:, I_BACK] = B1
    state_new[:, I_RHOM] = rho_m1
    state_new[:, I_RHOI] = rho_i1
    state_new[:, I_RHOM_TOT] = rho_m1.sum(axis=1)
    state_new[:, I_RHOI_TOT] = rho_i1.sum(axis=1)
    state_new[:, I_PEEQ] = peeq0 + dpeeq
    state_new[:, I_WP] = Wp0 + dWp

    return sigma, state_new, energy_new
