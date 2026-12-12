"""
vumat_crystal_plasticity.py  -  finite-strain, rate-dependent crystal plasticity
================================================================================

Python port of IMPLICITUPDATE3RD from vumat_OPENCODED.for ("the working
explicit, open-coded one"), cast in the material contract used by the explicit
driver (see vumat_neo_hookean.py for the full contract text).

Model (single FCC crystal, 12 {111}<110> slip systems)
    F = Fe Fp                          multiplicative split
    Lp   = sum_m  gdot_m  s_m (x) n_m  plastic velocity gradient (reference
                                       slip vectors, as in the Fortran)
    Fp_{n+1} = (I + Lp_n dt)/det^(1/3) Fp_n     <- rates from the PREVIOUS step
    Fe   = F Fp^-1
    E    = (Fe^T Fe - I)/2             elastic Green strain
    S    = C : E                       2nd PK on the intermediate configuration
    sigma= Fe S Fe^T / det Fe          Cauchy stress
    tau_m= s_m . S . n_m               resolved shear stress
    s_m' = s_m + dt sum_j A_mj |gdot_j| h0 sgn(1-s_j/ss) |1-s_j/ss|^ah   (old gdot)
    gdot_m = sgn(tau_m) g0 (|tau_m| / s_m')^(1/am)                       (new)

It is explicit in the slip rates: Fp and the slip resistance are advanced with
the rates of the previous step, the new rates come from the new stress. That
makes it cheap and tangent-free, and conditionally stable in dt (see "Time
step" below).


STATE VARIABLES  (50)    [Fortran SDV numbers in brackets]
-----------------------------------------------------------
    psi1 psi2 psi3        Euler angles [rad] (Kocks, as calc_Dir_Cos)   [1-3]
    Fp_11 ... Fp_33       plastic deformation gradient, row-major       [13-21]
    gdot_1 ... gdot_12    slip rates                                    [22-33]
    gacc_1 ... gacc_12    accumulated |slip| per system                 [34-45]
    tauc_1 ... tauc_12    slip resistance (threshold stress)            [46-57]
    PEEQ                  equivalent plastic strain (Fortran definition)[82]
    Wp                    plastic dissipation, per unit REF. volume     [83]

Deliberately NOT carried over from the Fortran SDV list:
    4-12   rel_spin (= R from Abaqus' stretchNew): only needed to rotate the
           stress into Abaqus' corotational frame. This driver works in the
           fixed global frame, so sigma is returned as is (no R^T sigma R).
    58-81  back stresses 1 and 2, and props 15-18: IMPLICITUPDATE3RD never
           uses them (in the Fortran they are stored uninitialised).
    84-92  SPK2: recomputed every step from Fp and F, never read back.

Orientation lives in the state (as in the Fortran), so a polycrystal is a
matter of overwriting state[:, 0:3] per integration point after
initial_state() - see set_orientation().

Differences from the Fortran, all deliberate
  * stress is the Cauchy stress in the global frame (see above)
  * energies are per unit REFERENCE volume, not per unit mass
  * energy_new is the total internal energy (stored + dissipated), advanced
    with the trapezoidal stress power 1/2 (P_old + P_new):(F_new - F_old);
    Wp (state) is the dissipated part
  * the first-step "totalTime <= dt or dt == 1" initialisation hack is gone;
    initial_state() does that job

Time step
---------
The explicit slip update is stable only if dt * (stiffness of the rate law) is
O(1). With f'(tau) = gdot/(m tau) and an elastic stiffness of order C44 the
limit is roughly dt < 2 m tau / (C44 gdot). It tightens as the strain rate
rises. The driver's dt (wave speed) is normally far below this; if you
mass-scale heavily, halve dt and check the stress does not change.

Units are whatever you use consistently (the test case uses mm, N, s, MPa).
"""

import numpy as np

MATERIAL_NAME = "Rate-dependent finite-strain crystal plasticity (FCC, explicit slip update)"

# props 1-14 of the Fortran, same order
PROPS_NAMES = ("C11", "C12", "C44",          # cubic elastic constants
               "psi", "theta", "phi",        # initial Euler angles [deg]
               "g0", "am",                   # reference shear rate, rate sensitivity m
               "s0",                         # initial slip resistance
               "h0", "s_sat", "ah",          # hardening: rate, saturation, exponent
               "A00", "A01")                 # coplanar / non-coplanar interaction

NSLIP = 12

# ---- state layout ----------------------------------------------------
I_PSI = slice(0, 3)
I_FP = slice(3, 12)
I_GDOT = slice(12, 24)
I_GACC = slice(24, 36)
I_TAUC = slice(36, 48)
I_PEEQ = 48
I_WP = 49

STATE_NAMES = (
    ("psi1", "psi2", "psi3")
    + tuple("Fp_%d%d" % (i, j) for i in (1, 2, 3) for j in (1, 2, 3))
    + tuple("gdot_%d" % m for m in range(1, NSLIP + 1))
    + tuple("gacc_%d" % m for m in range(1, NSLIP + 1))
    + tuple("tauc_%d" % m for m in range(1, NSLIP + 1))
    + ("PEEQ", "Wp")
)
NSTATEV = len(STATE_NAMES)
assert NSTATEV == 50

# fields the driver writes to XDMF by default (50 SDVs per frame is a lot)
STATE_OUTPUT = ("PEEQ", "Wp")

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


def hardening_matrix(A00, A01):
    """Interaction matrix: A00 inside each coplanar block of 3, A01 elsewhere."""
    A = np.full((NSLIP, NSLIP), A01)
    for b in range(0, NSLIP, 3):
        A[b:b + 3, b:b + 3] = A00
    return A


def initial_state(nblock, props):
    """Reference configuration: Fp = I, no slip, slip resistance = s0.
    Orientation = Euler angles from props, the same for every point."""
    p = dict(zip(PROPS_NAMES, props))
    st = np.zeros((nblock, NSTATEV))
    st[:, 0] = np.radians(p["psi"])
    st[:, 1] = np.radians(p["theta"])
    st[:, 2] = np.radians(p["phi"])
    st[:, I_FP] = np.eye(3).ravel()
    st[:, I_TAUC] = p["s0"]
    return st


def set_orientation(state, euler_deg):
    """Per-point orientation (polycrystal). euler_deg: (n,3) or (3,) [deg]."""
    state[:, I_PSI] = np.radians(np.asarray(euler_deg, dtype=float))
    return state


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
    tc0 = state_old[:, I_TAUC]
    peeq0 = state_old[:, I_PEEQ]
    Wp0 = state_old[:, I_WP]

    # ---- crystal geometry in the lab frame --------------------------
    g = direction_cosines(psi)                           # (n,3,3)
    xs = np.einsum("cij,mj->cmi", g, XS_XTAL)            # slip directions (n,12,3)
    xm = np.einsum("cij,mj->cmi", g, XM_XTAL)            # plane normals   (n,12,3)
    C0 = elastic_tensor(p["C11"], p["C12"], p["C44"])
    A = hardening_matrix(p["A00"], p["A01"])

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

        # ---- slip resistance, advanced with the old rates -----------
        x = 1.0 - tc0 / p["s_sat"]
        sgn = np.where(x >= 0.0, 1.0, -1.0)
        drive = np.abs(gd0) * p["h0"] * sgn * np.abs(x) ** p["ah"]
        tc1 = tc0 + np.einsum("ij,cj->ci", A, drive) * dt

        # ---- new slip rates (power law) -----------------------------
        sgn_t = np.where(tau >= 0.0, 1.0, -1.0)
        gd1 = sgn_t * p["g0"] * (np.abs(tau) / tc1) ** (1.0 / p["am"])

    # Fortran aborts on these; so do we, with the element number
    if np.any(tc1 < 0.0):
        raise RuntimeError("Negative slip resistance at t=%g (element %d)"
                           % (t, int(np.argwhere(tc1 < 0.0)[0, 0])))
    bad = ~(np.isfinite(gd1).all(axis=1) & np.isfinite(sigma).all(axis=(1, 2)))
    if np.any(bad):
        raise RuntimeError("Non-finite slip rate/stress at t=%g (element %d): "
                           "dt too large for the explicit slip update?"
                           % (t, int(np.flatnonzero(bad)[0])))

    # ---- dissipation, PEEQ, accumulated slip --------------------------
    dWp = np.sum(np.abs(tau * gd1 * dt), axis=1)
    dev = sigma - (np.trace(sigma, axis1=1, axis2=2) / 3.0)[:, None, None] * I
    vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
    dpeeq = np.divide(dWp, vm, out=np.zeros(n), where=vm > 0.0)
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
    state_new[:, I_PEEQ] = peeq0 + dpeeq
    state_new[:, I_WP] = Wp0 + dWp

    return sigma, state_new, energy_new
