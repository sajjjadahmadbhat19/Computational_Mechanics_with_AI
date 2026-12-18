"""
vumat_dd_crystal_plasticity_bcc_implicit.py  -  finite-strain, dislocation-density (DD)
based crystal plasticity for BCC single crystals, IMPLICIT (backward Euler) stress update
================================================================================

Same vumat as vumat_dd_crystal_plasticity_bcc.py (same PROPS_NAMES, same 160 state
variables in the same order, same helper functions, same call
    sigma, state_new, energy_new = vumat(t, dt, props, F_old, F_new, stress_old,
                                         state_old, energy_old)
), but the explicit update (slip rates of the previous step) is replaced by the implicit
update of rho-CP DDCPStressUpdate.C: the slip rates of THIS step are the unknowns and are
found by Newton iteration so that  gdot = f(gdot)  holds at the end of the step.

Taken from the C++ (NR_residual, computeQpStress)
  * unknowns: the 24 slip rates; converged when gdot_k = f_k(gdot) for all k
  * Fp_inv_new = Fp_inv_old . inv( exp(L_p dt) ),  exp(A) = I + A sin(w)/w + A^2 (1-cos(w))/w^2,
    w = sqrt(A:A/2),  L_p = sum_k gdot_k xs0_k (x) xm0_k
  * Fe = F1 Fp_inv,  E = (Fe^T Fe - I)/2,  S = C(T):E,  sigma = Fe S Fe^T / det Fe
  * tau_k = xs_k . sigma . xm_k in the CURRENT configuration (xs = Fe xs0, xm = xm0 Fe^-1)
  * densities from the new rates, mean free path from the OLD densities, floored at rho_min
  * back stress from the NEW densities and the old back stress
  * athermal resistance s_a from the NEW densities
  * flow rule gdot = gdot0 exp(-dF/(kB T) (1 - x^p)^q) sgn(tau_eff),  x = (|tau_eff| - s_a)/s_t
  * sub-incrementation: if Newton fails, the increment is halved (F interpolated linearly)
    and each half solved from the start state, recursively (up to 2**MAX_DEPTH pieces);
    after that RuntimeError is raised (the FE solver then cuts its own step).

Deliberate differences from the C++
  * Newton variable: a monotone reparametrisation z of the effective stress (z = x^p on the
    active branch) instead of the raw rates, because the exponential flow rule has infinite
    slope at the threshold. Same equations, same converged answer, more robust root finder.
    The Jacobian is analytic and includes the geometry (the C++ uses C0 only).
  * below the threshold the rate decays smoothly (C_REG) instead of the constant gdot_floor
  * the stiffness is rotated with the orientation stored in the state (as in the explicit
    vumat), not with the C++'s stored dir_cos
  * an increment is also split when a slip increment exceeds DG_MAX or a density changes by
    more than DRHO_MAX (accuracy control: the densities are advanced with the new rates)
  * x > 1 is not an error (sign preserving power, as in the C++)

Tangent (optional, flag tangent=True)
  vumat(..., tangent=True) returns a 4th output ddsdde (n,6,6): the approximate tangent
  of DDCPStressUpdate.C ("Jacobian" at the end of computeQpStress), see cpp_tangent().
  Default tangent=False returns the usual 3 outputs, so the call is unchanged.
  Everything about the material (update AND tangent) is in this one file.

Units: mm, N, s, MPa, K; densities 1/mm^2; k_B = 1.3806503e-20 N mm/K.
State variables (160): see STATE_NAMES (identical to the explicit vumat; PEEQ = index 156).
"""

import numpy as np

MATERIAL_NAME = "Dislocation-density based finite-strain crystal plasticity (BCC, implicit)"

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
    "dC11_dT", "dC12_dT", "dC44_dT", "dG_dT",  # moduli decrease per kelvin
)

NSLIP = 24

# ---- state layout ----------------------------------------------------
def _slip_block(k):
    """k-th per-slip-system array after psi (3) and Fp (9)."""
    return slice(12 + k * NSLIP, 12 + (k + 1) * NSLIP)


I_PSI = slice(0, 3)
I_FP = slice(3, 12)
I_GDOT, I_GACC, I_TAUC, I_BACK, I_RHOM, I_RHOI = (_slip_block(k) for k in range(6))
I_PEEQ = 12 + 6 * NSLIP
I_WP = I_PEEQ + 1
I_RHOM_TOT = I_PEEQ + 2
I_RHOI_TOT = I_PEEQ + 3

STATE_NAMES = (
    ("psi1", "psi2", "psi3")
    + tuple("Fp_%d%d" % (i, j) for i in (1, 2, 3) for j in (1, 2, 3))
    + tuple("%s_%d" % (nm, m)
            for nm in ("gdot", "gacc", "tauc", "back", "rhom", "rhoi")
            for m in range(1, NSLIP + 1))
    + ("PEEQ", "Wp", "rhom_total", "rhoi_total")
)
NSTATEV = len(STATE_NAMES)
assert NSTATEV == 160

STATE_OUTPUT = ("PEEQ", "Wp", "rhom_total", "rhoi_total")

# ---- BCC slip systems, order of rho-CP bcc_slip_sys.in --------------
# 0-11: {110}<111>    12-23: {112}<111>
_NORMALS = np.array([[ 0,  1, -1], [ 1,  0,  1], [-1, -1,  0],
                  [ 0, -1,  1], [ 1,  0, -1], [-1,  1,  0],
                  [ 0,  1,  1], [-1,  0, -1], [ 1, -1,  0],
                  [ 0, -1, -1], [-1,  0,  1], [ 1,  1,  0],
                  [-2, -1, -1], [ 1, -1,  2], [ 1,  2, -1],
                  [ 2, -1, -1], [-1, -1,  2], [-1,  2, -1],
                  [-1, -1, -2], [-1,  2,  1], [ 2, -1,  1],
                  [-1,  1,  2], [-1, -2, -1], [ 2,  1, -1]], dtype=float)
_DIRS = np.array([[-1,  1,  1], [-1,  1,  1], [-1,  1,  1],
               [ 1,  1,  1], [ 1,  1,  1], [ 1,  1,  1],
               [ 1,  1, -1], [ 1,  1, -1], [ 1,  1, -1],
               [ 1, -1,  1], [ 1, -1,  1], [ 1, -1,  1],
               [-1,  1,  1], [-1,  1,  1], [-1,  1,  1],
               [ 1,  1,  1], [ 1,  1,  1], [ 1,  1,  1],
               [ 1,  1, -1], [ 1,  1, -1], [ 1,  1, -1],
               [ 1, -1,  1], [ 1, -1,  1], [ 1, -1,  1]], dtype=float)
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
    """NSLIP x NSLIP matrix with `diag` on the diagonal and `off` elsewhere."""
    M = np.full((NSLIP, NSLIP), float(off))
    np.fill_diagonal(M, diag)
    return M


def moduli_at_temperature(p):
    """Copy of the property dict with C11, C12, C44, G evaluated at p["temp"]."""
    q = dict(p)
    for name in ("C11", "C12", "C44", "G"):
        q[name] = p[name] - p["d%s_dT" % name] * p["temp"]
    return q


def initial_state(nblock, props):
    """Reference configuration: Fp = I, no slip, no back stress, initial
    densities and orientation from props."""
    p = moduli_at_temperature(dict(zip(PROPS_NAMES, props)))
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
# constitutive laws, each (n,24) -> (n,24)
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



I3 = np.eye(3)
DG_MAX = 0.02        # largest slip increment per system in one sub-increment
DRHO_MAX = 0.25      # largest relative density change per system in one sub-increment
MAX_DEPTH = 10       # at most 2**MAX_DEPTH sub-increments of one increment
MAX_NR = 60          # Newton iterations per sub-increment before it is split
C_REG = 0.01         # decay length of the rate law below threshold, as a fraction of s_t
STEP_Z = 0.3         # largest Newton change of z
NS = NSLIP


class _Split(Exception):
    """The sub-increment is too hard: halve it."""

def _update_point(F_old, F_new, statev, p, dt):
    g = direction_cosines(statev[None, I_PSI])[0]
    ctx = dict(p=p,
               s0=XS_XTAL @ g.T, m0=XM_XTAL @ g.T,            # xs0, xm0 (n,3)
               Crot=np.einsum("ia,jb,kc,ld,abcd->ijkl", g, g, g, g, p["C0"],
                              optimize=True).reshape(9, 9))
    ctx["P"] = ctx["s0"][:, :, None]*ctx["m0"][:, None, :]
    Fp = statev[I_FP].reshape(3, 3)
    st = dict(Fpinv=np.linalg.inv(Fp), rm=statev[I_RHOM].copy(), ri=statev[I_RHOI].copy(),
              B=statev[I_BACK].copy(), gd=statev[I_GDOT].copy(),
              gacc=statev[I_GACC].copy(), peeq=statev[I_PEEQ], Wp=statev[I_WP],
              sa=statev[I_TAUC].copy(), sigma=None)
    st = _advance(ctx, F_old, F_new, dt, st, 0)

    new = statev.copy()
    new[I_FP] = np.linalg.inv(st["Fpinv"]).ravel()
    new[I_GDOT] = st["gd"]
    new[I_GACC] = st["gacc"]
    new[I_TAUC] = st["sa"]
    new[I_BACK] = st["B"]
    new[I_RHOM] = st["rm"]
    new[I_RHOI] = st["ri"]
    new[I_RHOM_TOT] = st["rm"].sum()
    new[I_RHOI_TOT] = st["ri"].sum()
    new[I_PEEQ] = st["peeq"]
    new[I_WP] = st["Wp"]
    return st["sigma"], new


def _advance(ctx, F0, F1, dt, st, depth):
    """Integrate from F0 to F1 over dt, splitting in halves when a sub-increment fails."""
    try:
        return _substep(ctx, F1, dt, st)
    except _Split:
        if depth >= MAX_DEPTH:
            raise RuntimeError("DD crystal plasticity: sub-incrementation did not converge")
    Fm = 0.5*(F0 + F1)
    st = _advance(ctx, F0, Fm, 0.5*dt, st, depth + 1)
    return _advance(ctx, Fm, F1, 0.5*dt, st, depth + 1)


def _substep(ctx, F1, dt, st):
    p = ctx["p"]; s0, m0, P, Crot = ctx["s0"], ctx["m0"], ctx["P"], ctx["Crot"]
    A, H = p["A"], p["H"]
    q, pp, st_ = p["q"], p["p"], p["s_t"]
    Q, g0, gthr = p["barrier"], p["gdot0"], p["gthr"]
    cr = C_REG*st_
    b, kr = p["b"], p["alpha"]
    rho_min = p["rho_min"]

    Fpinv0, rm0, ri0, B0 = st["Fpinv"], st["rm"], st["ri"], st["B"]
    rho0 = rm0 + ri0
    S0 = slip_resistance(rho0[None], p)[0]               # s_a at the start of the sub-increment
    zl = -2.0*S0/st_
    # density rates per unit |slip| (mean free path from the OLD densities, as the C++)
    Lm = np.sqrt(rho0 @ H.T)
    am = ((p["k_mul"] - p["k_trap"])*Lm - p["k_ann"]*p["R_c"]*rm0)/b
    ai = p["k_trap"]*Lm/b - p["k_dyn"]*ri0
    h0 = kr*p["G"]*b                                          # k_rho G b

    def R_of(zeta):
        d = 1.0 - zeta; ad = np.abs(d)
        r = g0*np.exp(np.minimum(-Q*np.sign(d)*ad**q, 80.0))
        return r, r*Q*q*np.maximum(ad, 1e-12)**(q - 1.0)

    def rate_map(z):
        pos = z > 0.0; neg = z < zl
        zp = np.maximum(z, 0.0); zn = np.maximum(zl - z, 0.0)
        Rp, dRp = R_of(zp); Rn, dRn = R_of(zn)
        e1 = np.exp(np.minimum(st_*z, 0.0)/cr)
        e2 = np.exp(np.minimum(-(2.0*S0 + st_*z), 0.0)/cr)
        gd = np.where(pos, Rp, np.where(neg, -Rn, gthr*(e1 - e2)))
        dgd = np.where(pos, dRp, np.where(neg, dRn, gthr*st_/cr*(e1 + e2)))
        branch = np.where(pos, 1.0, np.where(neg, -1.0, 0.0))
        zeta = np.where(pos, zp, np.where(neg, zn, 0.0))
        return gd, dgd, branch, zeta

    def response(dgam):
        """Fp_inv, Fe, sigma, 2nd PK and resolved shear stresses for slip increments dgam."""
        Am = np.tensordot(dgam, P, 1)
        om = np.sqrt(0.5*np.sum(Am*Am))
        Ex = I3 + Am if om == 0.0 else I3 + Am*np.sin(om)/om + (Am @ Am)*(1.0 - np.cos(om))/om**2
        Fpinv = Fpinv0 @ np.linalg.inv(Ex)
        Fe = F1 @ Fpinv
        J = np.linalg.det(Fe)
        if not (J > 0 and np.isfinite(J)):
            return None
        Fei = np.linalg.inv(Fe)
        E = 0.5*(Fe.T @ Fe - I3)
        Sx = (Crot @ E.ravel()).reshape(3, 3)
        sigma = Fe @ Sx @ Fe.T/J
        xs = s0 @ Fe.T; xm = m0 @ Fei                         # Fe xs0, xm0 Fe^-1
        tau = np.einsum("ai,ij,aj->a", xs, sigma, xm)
        return Fpinv, Fe, J, sigma, tau

    def evaluate(z):
        gd, dgd, branch, zeta = rate_map(z)
        dgam = dt*gd
        if not np.all(np.isfinite(dgam)) or np.max(np.abs(dgam)) > 0.5:
            return None
        resp = response(dgam)
        if resp is None:
            return None
        Fpinv, Fe, J, sigma, tau = resp
        adg = np.abs(dgam)
        rm_u = rm0 + am*adg; ri_u = ri0 + ai*adg
        rm1 = np.maximum(rm_u, rho_min); ri1 = np.maximum(ri_u, rho_min)
        rho1 = rm1 + ri1
        sgnb = np.where(tau - B0 >= 0.0, 1.0, -1.0)
        B = B0 + (p["k_bs1"]*h0*np.sqrt(rho1)*sgnb - p["k_bs2"]*B0)*adg
        sa = slip_resistance(rho1[None], p)[0]
        teff = tau - B
        Th = np.where(branch == 0.0, S0 + st_*z, branch*(sa + st_*zeta**(1.0/pp)))
        return (teff - Th, dgam, gd, dgd, branch, zeta, Fpinv, Fe, J, sigma, tau, B, sa,
                rm1, ri1, rho1, rm_u, ri_u, sgnb, adg)

    # ---- starting point: previous rates where slipping, elastic trial otherwise ----
    resp0 = response(np.zeros(NS))
    teff_tr = resp0[4] - B0
    z = (np.clip(teff_tr, -0.98*S0, 0.98*S0) - S0)/st_
    gp = st["gd"]
    shape = -np.log(np.maximum(np.abs(gp), 1e-300)/g0)/Q
    zeta_p = 1.0 - np.sign(shape)*np.abs(shape)**(1.0/q)
    ok = (np.abs(gp) > 1e-20) & (shape < 1.0) & (zeta_p > 0.0)
    z = np.where(ok, np.where(gp >= 0.0, zeta_p, zl - zeta_p), z)

    cur = evaluate(z)
    tol = 1e-9*max(S0.max(), 1.0)
    for it in range(MAX_NR + 1):
        if cur is None:
            raise _Split()
        (r, dgam, gd, dgd, branch, zeta, Fpinv, Fe, J, sigma, tau, B, sa,
         rm1, ri1, rho1, rm_u, ri_u, sgnb, adg) = cur
        if np.max(np.abs(r)) < tol:
            break
        if it == MAX_NR:
            raise _Split()
        # ---- analytic Jacobian dr/dz (first order in the plastic increment) ----
        Ce = Fe.T @ Fe
        dE = -dt*0.5*((Ce @ P) + (Ce @ P).transpose(0, 2, 1))            # d E / d gdot_b (n,3,3)
        dS = (Crot @ dE.reshape(NS, 9).T).T.reshape(NS, 3, 3)
        Qa = s0 @ Ce                                                       # (Fe^T Fe) xs0
        dtau = np.einsum("ai,bij,aj->ab", Qa, dS, m0)/J                    # d tau_a / d gdot_b
        sg = np.where(gd >= 0.0, 1.0, -1.0)
        drho = (am*(rm_u >= rho_min) + ai*(ri_u >= rho_min))*sg*dt        # d rho_b / d gdot_b
        dB = np.zeros((NS, NS))
        dB[np.arange(NS), np.arange(NS)] = (
            (p["k_bs1"]*h0*np.sqrt(rho1)*sgnb - p["k_bs2"]*B0)*sg*dt
            + p["k_bs1"]*h0*0.5/np.sqrt(rho1)*drho*sgnb*adg)
        sumA = A @ rho1
        dsa = 0.5*h0*A*drho[None, :]/np.sqrt(sumA)[:, None]               # d s_a_a / d gdot_b
        dTh_dz = np.where(branch == 0.0, st_, st_/pp*zeta**(1.0/pp - 1.0))
        Jm = (dtau - dB - branch[:, None]*dsa)*dgd[None, :] - np.diag(dTh_dz)
        dz = np.clip(np.linalg.solve(Jm, -r), -STEP_Z, STEP_Z)
        step = 1.0
        for _ in range(40):
            trial = evaluate(z + step*dz)
            if trial is not None and np.linalg.norm(trial[0]) < (1 - 1e-4*step)*np.linalg.norm(r):
                break
            step *= 0.5
        else:
            raise _Split()
        z, cur = z + step*dz, trial

    # ---- accuracy control of the explicit density update ----
    if np.max(np.abs(dgam)) > DG_MAX:
        raise _Split()
    if max(np.max(np.abs(rm1 - rm0)/rm0), np.max(np.abs(ri1 - ri0)/ri0)) > DRHO_MAX:
        raise _Split()

    dWp = np.sum(np.abs(tau*dgam))
    dev = sigma - np.trace(sigma)/3*I3
    vm = np.sqrt(1.5*np.sum(dev*dev))
    return dict(Fpinv=Fpinv, rm=rm1, ri=ri1, B=B, gd=gd, gacc=st["gacc"] + np.abs(dgam),
                peeq=st["peeq"] + (dWp/vm if vm > 1e-16 else dWp), Wp=st["Wp"] + dWp,
                sa=sa, sigma=sigma)


# ---------------------------------------------------------------------
# approximate tangent of DDCPStressUpdate.C (Jacobian)
# ---------------------------------------------------------------------
# C++ (after the sub-incrementation)
#     ddpdsig_ijkl = sum_n (xs_i xm_j + xm_i xs_j)(xs_k xm_l + xm_k xs_l)
#                          * |gdot_n| p q (dF0/kT) (1 - x^p)^(q-1) x^(p-1) / s_t * dt/4
#                  = sum_n K_n symP_n (x) symP_n ,   K_n = dt d gdot_n / d tau_n ,
#     x = (|tau_eff| - s_a)/s_t,  symP_n = sym(xs_n (x) xm_n)  (current configuration)
#     Jacobian = [ I + C : ddpdsig ]^-1 : C                    (C = rotated stiffness)
# It maps the increment of the Cauchy stress to the strain increment and ignores the
# dependence of the rate law on densities, back stress and geometry (not consistent, but
# close: Newton in the FE solver converges in a few iterations). The solver wants an Abaqus
# ddsdde (Jaumann rate of Kirchhoff stress / J) = D + sigma (x) I; that term is added.
# Order 11,22,33,12,13,23, engineering shear (the solver's convention).
# Differences from the C++ line: |.|^(q-1) (the positive slope; the C++ sign preserving
# power gives a negative slope beyond x = 1); inactive systems (|tau_eff| <= s_a) give 0.
_IJ = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]      # solver's Voigt order
_MIJ = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]     # Mandel order used inside
_W = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])


def _mandel_vec(T):
    return np.array([w*T[i, j] for w, (i, j) in zip(_W, _MIJ)])


def _mandel_mat(D):
    return np.array([[_W[a]*_W[b]*D[i, j, k, l] for b, (k, l) in enumerate(_MIJ)]
                     for a, (i, j) in enumerate(_MIJ)])


def _from_mandel(M):
    D = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_MIJ):
        for b, (k, l) in enumerate(_MIJ):
            v = M[a, b]/(_W[a]*_W[b])
            for (r, s) in {(i, j), (j, i)}:
                for (u, w) in {(k, l), (l, k)}:
                    D[r, s, u, w] = v
    return D


def cpp_tangent(F, state, sigma, p, dt):
    """Abaqus-type 6x6 ddsdde at the end of an increment.
    F: deformation gradient, state: NEW state (1-D), sigma: new Cauchy stress,
    p: the props dict built in vumat (C0, barrier, s_t, p, q), dt: time increment."""
    g = direction_cosines(state[None, I_PSI])[0]
    s0 = XS_XTAL @ g.T; m0 = XM_XTAL @ g.T                          # intermediate config
    Fe = F @ np.linalg.inv(state[I_FP].reshape(3, 3))
    xs = s0 @ Fe.T; xm = m0 @ np.linalg.inv(Fe)                     # current configuration
    tau = np.einsum("ai,ij,aj->a", xs, sigma, xm)
    over = np.abs(tau - state[I_BACK]) - state[I_TAUC]              # |tau_eff| - s_a
    x = np.maximum(over, 0.0)/p["s_t"]
    inner = np.abs(1.0 - x**p["p"])
    dgdt = np.where(over > 0.0,
                    np.abs(state[I_GDOT])*p["p"]*p["q"]*p["barrier"]*inner**(p["q"] - 1.0)
                    * np.maximum(x, 1e-12)**(p["p"] - 1.0)/p["s_t"], 0.0)
    K = dt*dgdt                                                     # (n,)

    SymP = 0.5*(xs[:, :, None]*xm[:, None, :] + xm[:, :, None]*xs[:, None, :])
    V = np.array([_mandel_vec(P) for P in SymP])                    # (n,6)
    S_M = (V*K[:, None]).T @ V                                      # sum K symP (x) symP
    Crot = np.einsum("ia,jb,kc,ld,abcd->ijkl", g, g, g, g, p["C0"], optimize=True)
    C_M = _mandel_mat(Crot)
    D = _from_mandel(np.linalg.solve(np.eye(6) + C_M @ S_M, C_M))   # [I + C:ddpdsig]^-1 : C
    return np.array([[D[i, j, k, l] + sigma[i, j]*I3[k, l] for (k, l) in _IJ]
                     for (i, j) in _IJ])


# ---------------------------------------------------------------------
# the material routine
# ---------------------------------------------------------------------
def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old, tangent=False):
    """Returns sigma, state_new, energy_new; with tangent=True also ddsdde (n,6,6)."""
    p = moduli_at_temperature(dict(zip(PROPS_NAMES, props)))
    p["C0"] = elastic_tensor(p["C11"], p["C12"], p["C44"])
    p["barrier"] = p["c_dF"] * p["G"] * p["b"] ** 3 / (p["k_B"] * p["temp"])
    p["gthr"] = p["gdot0"] * np.exp(-p["barrier"])
    p["A"] = slip_matrix(p["A_self"], p["A_lat"])
    p["H"] = slip_matrix(1.0, p["h_lat"])
    n = F_new.shape[0]

    sigma = np.empty((n, 3, 3))
    state_new = np.empty_like(state_old)
    ddsdde = np.empty((n, 6, 6)) if tangent else None
    with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
        for c in range(n):
            try:
                sigma[c], state_new[c] = _update_point(F_old[c], F_new[c], state_old[c], p, dt)
                if tangent:
                    ddsdde[c] = cpp_tangent(F_new[c], state_new[c], sigma[c], p, dt)
            except np.linalg.LinAlgError as err:
                raise RuntimeError("Singular matrix at t=%g (point %d): %s" % (t, c, err))

    # ---- total internal energy per unit reference volume (as the explicit vumat) ----
    def first_piola(F, sig):
        return np.linalg.det(F)[:, None, None] * (
            sig @ np.swapaxes(np.linalg.inv(F), 1, 2))

    P_old = first_piola(F_old, stress_old)
    P_new = first_piola(F_new, sigma)
    energy_new = energy_old + 0.5 * np.sum((P_old + P_new) * (F_new - F_old), axis=(1, 2))
    if tangent:
        return sigma, state_new, energy_new, ddsdde
    return sigma, state_new, energy_new
