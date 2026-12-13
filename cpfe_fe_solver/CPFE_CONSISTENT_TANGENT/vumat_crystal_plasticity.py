"""
vumat_crystal_plasticity_implicit.py  -  finite-strain crystal plasticity, implicit
===================================================================================

Implicit counterpart of vumat_crystal_plasticity.py: same model, same props, same
50 state variables, same vumat() signature. Port of IMPLICITUPDATE /
NEWTON_RAPHSON from the Abaqus VUMAT (Kalidindi two-level scheme).

Per increment, with A = Fe_tr^T Fe_tr,  Fe_tr = F_{n+1} Fp_n^-1:

  outer loop (fixed point on the 12 slip resistances s)
    inner loop (Newton-Raphson on the 2nd PK stress T, 6 components)
        R(T) = T - T_tr + dt sum_m gdot_m(T, s) C : sym(A P_m)  = 0
        J    = I + dt sum_m [C : sym(A P_m)] (x) P_m  dgdot_m/dtau_m
        T   <- T - clip(J^-1 R, +-(2/3) s0)
    s_new = s_n + dt sum_j A_mj h0 sgn(1-s_j/ss) |1-s_j/ss|^ah |gdot_j|
  until |s_new - s| is small

then  Fp_{n+1} = (I + dt Lp)/det^(1/3) Fp_n,   sigma = Fe T Fe^T / det Fe.
P_m = s_m (x) n_m.  As in the Fortran, T comes from the linearised elastic
strain, so it differs from C:E(Fe) by terms of second order in the slip
increment.

Differences from the Fortran
  * tolerances and the step clip scale with s0 (the Fortran has s0 = 16 built in)
    and the tolerances are much tighter
  * non-convergence is never ignored: the Fortran sets iconv but the caller does
    not read it. Here the failed points are re-integrated in 2, 4, 8, ...
    substeps (F linear in time), and an error is raised if that fails too
  * the initial guess T_n is recovered from stress_old, F_old and Fp_n, so no
    extra state variables (Fortran SDV 84-92) are needed
  * the linear solve is pivoted (numpy.linalg.solve)
  * the Newton step is limited as a whole and then line-searched; the Fortran
    clips each component separately, with no line search

Use
  Replace the import of vumat_crystal_plasticity by this module. Stable does not
  mean accurate: for a large increment, halve dt and check the stress.

Units are whatever you use consistently (the test case uses mm, N, s, MPa).
"""
import numpy as np

MATERIAL_NAME = "Rate-dependent finite-strain crystal plasticity (FCC, implicit NR update)"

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


# ---- solver controls ---------------------------------------------------
TOL_T = 1.0e-8        # inner: max |R| / s0
TOL_S = 1.0e-8        # outer: max |change in s| / s0
MAX_NEWTON = 100      # per outer iteration
MAX_HALVINGS = 30     # line search
MAX_OUTER = 50
CLIP = 2.0 / 3.0      # max change of a stress component per Newton step, x s0
MAX_CUTS = 8          # up to 2**8 substeps for points that do not converge

# filled on every call, for monitoring
LAST_SOLVE = {"max_newton": 0, "max_outer": 0, "max_substeps": 1}

# order of the 6 stress components: 11 22 33 12 23 13
_VI = np.array([0, 1, 2, 0, 1, 0])
_VJ = np.array([0, 1, 2, 1, 2, 2])


def _to6(T):
    return T[..., _VI, _VJ]


def _to33(v):
    T = np.empty(v.shape[:-1] + (3, 3))
    T[..., _VI, _VJ] = v
    T[..., _VJ, _VI] = v
    return T


def _stiffness(g, C0, X):
    """C : X in the lab frame. g (n,3,3), X (n,...,3,3)."""
    g = g.reshape((g.shape[0],) + (1,) * (X.ndim - 3) + (3, 3))
    gT = np.swapaxes(g, -1, -2)
    return g @ np.einsum("ijkl,...kl->...ij", C0, gT @ X @ g) @ gT


def _slip_rate(tau, s, p):
    """Power law and its derivative d(gdot)/d(tau)."""
    n = 1.0 / p["am"]
    r = np.abs(tau) / s
    gd = p["g0"] * r ** n * np.sign(tau)
    dgd = p["g0"] * n * r ** (n - 1.0) / s
    return gd, dgd


def _residual(dt, p, T, T_tr, D, Pv, s):
    gd, dgd = _slip_rate(np.einsum("cmk,ck->cm", Pv, T), s, p)
    return T - T_tr + dt * np.einsum("cm,cmk->ck", gd, D), dgd


def _newton_stress(dt, p, T, T_tr, D, Pv, s):
    """Inner loop: solve R(T) = 0 at fixed s. Works only on unconverged points.
    T, T_tr: (n,6); D, Pv: (n,12,6); s: (n,12).

    Globalisation: the Newton step is shortened as a whole (direction kept) to
    the CLIP limit, then halved until |R| decreases. The power law is so steep
    that a clipped step without this check can cycle."""
    T = T.copy()
    ok = np.zeros(T.shape[0], dtype=bool)
    act = np.arange(T.shape[0])
    tol = TOL_T * p["s0"]
    clip = CLIP * p["s0"]
    it = 0
    for it in range(1, MAX_NEWTON + 1):
        R, dgd = _residual(dt, p, T[act], T_tr[act], D[act], Pv[act], s[act])
        J = np.eye(6) + dt * np.einsum("cmj,cm,cmk->cjk", D[act], dgd, Pv[act])

        finite = np.isfinite(R).all(axis=1) & np.isfinite(J).all(axis=(1, 2))
        done = finite & (np.max(np.abs(R), axis=1) < tol)
        ok[act[done]] = True
        # a singular J (one slip system swamping the identity) fails that point
        # only, so that it is substepped instead of stopping the whole block
        regular = np.zeros_like(finite)
        regular[finite] = np.linalg.slogdet(J[finite])[0] != 0.0
        keep = regular & ~done
        act, R, J = act[keep], R[keep], J[keep]
        if act.size == 0:
            break

        dT = np.linalg.solve(J, R[..., None])[..., 0]
        big = np.max(np.abs(dT), axis=1)
        dT *= np.minimum(1.0, clip / np.maximum(big, 1.0e-300))[:, None]

        # backtracking line search, only for the points that need it
        norm0 = np.linalg.norm(R, axis=1)
        alpha = np.ones(act.size)
        search = np.arange(act.size)
        for _ in range(MAX_HALVINGS):
            c = act[search]
            Rt, _unused = _residual(dt, p, T[c] - alpha[search, None] * dT[search],
                                    T_tr[c], D[c], Pv[c], s[c])
            better = np.linalg.norm(Rt, axis=1) <= (1.0 - 1.0e-4 * alpha[search]) * norm0[search]
            search = search[~better]
            if search.size == 0:
                break
            alpha[search] *= 0.5
        T[act] -= alpha[:, None] * dT
    return T, ok, it


def _integrate(dt, p, g, F_new, Fp_n, s_n, T_n, sens=None):
    """One implicit increment (IMPLICITUPDATE). Rows with ok = False are garbage."""
    n = F_new.shape[0]
    I = np.eye(3)
    xs = np.einsum("cij,mj->cmi", g, XS_XTAL)
    xm = np.einsum("cij,mj->cmi", g, XM_XTAL)
    P = np.einsum("cmi,cmj->cmij", xs, xm)                  # Schmid tensors
    Pv = _to6(P + np.swapaxes(P, -1, -2)) * np.where(_VI == _VJ, 0.5, 1.0)
    C0 = elastic_tensor(p["C11"], p["C12"], p["C44"])
    A_h = hardening_matrix(p["A00"], p["A01"])

    Fe_tr = F_new @ np.linalg.inv(Fp_n)
    A = np.swapaxes(Fe_tr, 1, 2) @ Fe_tr
    T_tr = _to6(_stiffness(g, C0, 0.5 * (A - I)))
    AP = A[:, None] @ P
    D = _to6(_stiffness(g, C0, 0.5 * (AP + np.swapaxes(AP, -1, -2))))

    T = T_n.copy()
    s = s_n.copy()
    gd = np.zeros((n, NSLIP))
    ok = np.zeros(n, dtype=bool)
    act = np.arange(n)
    n_newton = n_outer = 0
    for n_outer in range(1, MAX_OUTER + 1):
        T[act], conv, it = _newton_stress(dt, p, T[act], T_tr[act], D[act],
                                          Pv[act], s[act])
        n_newton = max(n_newton, it)
        act = act[conv]
        if act.size == 0:
            break
        tau = np.einsum("cmk,ck->cm", Pv[act], T[act])
        gd[act], _ = _slip_rate(tau, s[act], p)

        x = 1.0 - s[act] / p["s_sat"]
        h = p["h0"] * np.sign(x) * np.abs(x) ** p["ah"] * np.abs(gd[act])
        s_new = s_n[act] + dt * h @ A_h.T
        err = np.max(np.abs(s_new - s[act]), axis=1)
        s[act] = s_new

        finite = np.isfinite(s_new).all(axis=1) & (s_new > 0.0).all(axis=1)
        done = finite & (err < TOL_S * p["s0"])
        ok[act[done]] = True
        act = act[finite & ~done]
        if act.size == 0:
            break

    Lp = np.einsum("cm,cmij->cij", gd, P)
    dFp = I + dt * Lp
    det = np.linalg.det(dFp)
    ok &= det > 0.0
    dFp /= np.where(det > 0.0, det, 1.0)[:, None, None] ** (1.0 / 3.0)
    Fp = dFp @ Fp_n
    Fe = F_new @ np.linalg.inv(np.where(ok[:, None, None], Fp, I))
    sigma = Fe @ _to33(T) @ np.swapaxes(Fe, 1, 2) / np.linalg.det(Fe)[:, None, None]
    tau = np.einsum("cmk,ck->cm", Pv, T)

    out = dict(ok=ok, sigma=sigma, T=T, s=s, Fp=Fp, gd=gd, tau=tau,
               n_newton=n_newton, n_outer=n_outer)
    if sens is not None:                 # sens = (dF, dFp_n, ds_n)
        dFp, ds, dT = (np.zeros_like(sens[1]), np.zeros_like(sens[2]),
                       np.zeros(sens[2].shape[:2] + (6,)))
        i = np.flatnonzero(ok)           # failed points are redone anyway
        if i.size:
            q = dict(Fe_tr=Fe_tr[i], P=P[i], Pv=Pv[i], D=D[i], T=T[i], s=s[i], Fp_n=Fp_n[i])
            dFp[i], ds[i], dT[i] = _sensitivity(dt, p, g[i], C0, A_h, q,
                                                *(a[i] for a in sens))
        out.update(dFp=dFp, ds=ds, dT=dT)
    return out


def _march(nsub, dt, p, g, F_old, F_new, Fp, s, T, exact=False):
    """Integrate the increment in nsub equal substeps and collect the totals."""
    n = F_new.shape[0]
    I = np.eye(3)
    ok = np.ones(n, dtype=bool)
    dWp, dpeeq, dgacc = np.zeros(n), np.zeros(n), np.zeros((n, NSLIP))
    h = dt / nsub
    if exact:                            # carried through the substeps
        dF = _DL[None] @ F_new[:, None]
        dFp, ds = np.zeros((n, 6, 3, 3)), np.zeros((n, 6, NSLIP))
    for k in range(1, nsub + 1):
        F = F_old + (k / nsub) * (F_new - F_old)
        r = _integrate(h, p, g, F, Fp, s, T,
                       ((k / nsub) * dF, dFp, ds) if exact else None)
        ok &= r["ok"]
        if exact:
            dFp, ds, dT = r["dFp"], r["ds"], r["dT"]
        # points that failed are redone from scratch; keep their inputs benign
        Fp = np.where(ok[:, None, None], r["Fp"], Fp)
        s = np.where(ok[:, None], r["s"], s)
        T = np.where(ok[:, None], r["T"], T)

        w = np.sum(np.abs(r["tau"] * r["gd"]), axis=1) * h
        dev = r["sigma"] - (np.trace(r["sigma"], axis1=1, axis2=2) / 3.0)[:, None, None] * I
        vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
        dWp += w
        dpeeq += np.divide(w, vm, out=np.zeros(n), where=vm > 0.0)
        dgacc += np.abs(r["gd"]) * h
        LAST_SOLVE["max_newton"] = max(LAST_SOLVE["max_newton"], r["n_newton"])
        LAST_SOLVE["max_outer"] = max(LAST_SOLVE["max_outer"], r["n_outer"])
    out = dict(ok=ok, sigma=r["sigma"], Fp=Fp, s=s, T=T, gd=r["gd"],
               dWp=dWp, dpeeq=dpeeq, dgacc=dgacc)
    if exact:
        Fpi = np.linalg.inv(np.where(ok[:, None, None], Fp, I))
        Fe = F_new @ Fpi
        dFe = dF @ Fpi[:, None] - Fe[:, None] @ dFp @ Fpi[:, None]
        out["ddsdde"] = _to_ddsdde(F_new, Fp, Fe, _to33(T), dFe, _to33(dT))
    return out


# ---------------------------------------------------------------------
# consistent tangent
# ---------------------------------------------------------------------
# Returned as ddsdde (n,6,6): d(J sigma)/J per unit strain d_kl (Jaumann rate of
# Kirchhoff stress / J), order 11 22 33 12 13 23, engineering shear (Abaqus).
_VOIGT_I = np.array([0, 1, 2, 0, 0, 1])
_VOIGT_J = np.array([0, 1, 2, 1, 2, 2])
_DL = np.zeros((6, 3, 3))                      # velocity-gradient directions
_DL[np.arange(6), _VOIGT_I, _VOIGT_J] += 0.5
_DL[np.arange(6), _VOIGT_J, _VOIGT_I] += 0.5


def _T(X):
    return np.swapaxes(X, -1, -2)


def _sensitivity(dt, p, g, C0, A_h, q, dF, dFp_n, ds_n):
    """Linearise ONE converged implicit update (exact). Unknowns (dT, ds):
        R_T = T - T_tr + dt sum gd_a(T,s) D_a            = 0
        R_s = s - s_n - dt A h(s) |gd(T,s)|              = 0
    dF, dFp_n: (n,e,3,3), ds_n: (n,e,12) for e directions.
    Returns dFp (n,e,3,3), ds (n,e,12), dT (n,e,6)."""
    Fe_tr, P, Pv, D, T, s, Fp_n = (q[k] for k in
                                   ("Fe_tr", "P", "Pv", "D", "T", "s", "Fp_n"))
    n, ne = dF.shape[:2]
    gd, dgd = _slip_rate(np.einsum("cmk,ck->cm", Pv, T), s, p)
    gds = -gd / (p["am"] * s)                                  # d gdot / d s

    Fpn_i = np.linalg.inv(Fp_n)[:, None]
    dFe_tr = dF @ Fpn_i - Fe_tr[:, None] @ dFp_n @ Fpn_i
    X = _T(dFe_tr) @ Fe_tr[:, None]
    dA = X + _T(X)
    dT_tr = _to6(_stiffness(g, C0, 0.5 * dA))
    dAP = dA[:, :, None] @ P[:, None]
    dD = _to6(_stiffness(g, C0, 0.5 * (dAP + _T(dAP))))        # (n,e,12,6)

    x = 1.0 - s / p["s_sat"]
    H = p["h0"] * np.sign(x) * np.abs(x) ** p["ah"] * np.sign(gd)
    dh = -p["h0"] * p["ah"] * np.abs(x) ** (p["ah"] - 1.0) / p["s_sat"]

    J = np.zeros((n, 18, 18))
    J[:, :6, :6] = np.eye(6) + dt * np.einsum("cmj,cm,cmk->cjk", D, dgd, Pv)
    J[:, :6, 6:] = dt * np.einsum("cmj,cm->cjm", D, gds)
    J[:, 6:, :6] = -dt * np.einsum("am,cm,cmk->cak", A_h, H * dgd, Pv)
    J[:, 6:, 6:] = np.eye(NSLIP) - dt * np.einsum(
        "am,cm->cam", A_h, dh * np.abs(gd) + H * gds)
    rhs = np.concatenate([dT_tr - dt * np.einsum("cm,cemk->cek", gd, dD), ds_n], axis=2)
    z = _T(np.linalg.solve(J, _T(rhs)))
    dT, ds = z[:, :, :6], z[:, :, 6:]

    dgdot = dgd[:, None] * np.einsum("cek,cmk->cem", dT, Pv) + gds[:, None] * ds
    M = np.eye(3) + dt * np.einsum("cm,cmij->cij", gd, P)
    dM = dt * np.einsum("cem,cmij->ceij", dgdot, P)
    c = np.linalg.det(M) ** (-1.0 / 3.0)
    tr = np.einsum("cij,ceji->ce", np.linalg.inv(M), dM)
    dMbar = c[:, None, None, None] * (dM - tr[:, :, None, None] * M[:, None] / 3.0)
    dFp = dMbar @ Fp_n[:, None] + (c[:, None, None] * M)[:, None] @ dFp_n
    return dFp, ds, dT


def _to_ddsdde(F, Fp, Fe, T33, dFe, dT33):
    """dFe, dT33: (n,6,3,3) -> (n,6,6)."""
    Fe1, T1 = Fe[:, None], T33[:, None]
    X = dFe @ T1 @ _T(Fe1)
    dtau = np.linalg.det(Fp)[:, None, None, None] * (X + _T(X) + Fe1 @ dT33 @ _T(Fe1))
    return _T(dtau[:, :, _VOIGT_I, _VOIGT_J]) / np.linalg.det(F)[:, None, None]


def _prisms_tangent(dt, p, g, F, Fp_n, Fp, s, T):
    """PRISMS-Plasticity calculatePlasticity.cc, "Computing Algorithmic Tangent
    Modulus", for slip only. It takes T = C:E(Fe), the hardening frozen and
    det(Fp) fixed, so it is APPROXIMATE for the update above.
      (I + Fe_tr sum_a gamma'_a S_a (x) [Fe C:sym(S_a)]) dFe = dF Fp^-1
    Its dP/dF terms 1-3 are d(tau) here; term 4 (-sigma_il delta_jk) is added by
    element.spatial_tangent."""
    n = F.shape[0]
    C0 = elastic_tensor(p["C11"], p["C12"], p["C44"])
    xs = np.einsum("cij,mj->cmi", g, XS_XTAL)
    xm = np.einsum("cij,mj->cmi", g, XM_XTAL)
    P = np.einsum("cmi,cmj->cmij", xs, xm)
    CS = _stiffness(g, C0, 0.5 * (P + _T(P)))
    T33 = _to33(T)
    tau = np.einsum("cij,cmij->cm", T33, P)
    _, dgd = _slip_rate(tau, s, p)

    Fpi = np.linalg.inv(Fp)
    Fe = F @ Fpi
    Fe_tr = F @ np.linalg.inv(Fp_n)
    L = (Fe_tr[:, None] @ P).reshape(n, NSLIP, 9)
    R = (Fe[:, None] @ CS).reshape(n, NSLIP, 9)
    K = np.eye(9) + np.einsum("cmi,cm,cmj->cij", L, dt * dgd, R)
    dF = _DL[None] @ F[:, None]
    rhs = (dF @ Fpi[:, None]).reshape(n, 6, 9)
    dFe = _T(np.linalg.solve(K, _T(rhs))).reshape(n, 6, 3, 3)
    X = _T(Fe)[:, None] @ dFe
    dT33 = _stiffness(g, C0, 0.5 * (X + _T(X)))
    return _to_ddsdde(F, Fp, Fe, T33, dFe, dT33)


# ---------------------------------------------------------------------
# the material routine
# ---------------------------------------------------------------------
def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old, tangent=None):
    """tangent: None -> (sigma, state_new, energy_new). "exact" or "prisms" ->
    a 4th item, ddsdde (n,6,6)."""
    if tangent not in (None, "exact", "prisms"):
        raise ValueError("tangent must be None, 'exact' or 'prisms'")
    exact = tangent == "exact"
    p = dict(zip(PROPS_NAMES, props))
    n = F_new.shape[0]
    LAST_SOLVE.update(max_newton=0, max_outer=0, max_substeps=1,
                      substeps=np.ones(n, dtype=int))

    psi = state_old[:, I_PSI]
    Fp0 = state_old[:, I_FP].reshape(n, 3, 3)
    s0 = state_old[:, I_TAUC]
    g = direction_cosines(psi)

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # converged stress of the last increment = initial guess
        Fe0 = F_old @ np.linalg.inv(Fp0)
        Fe0i = np.linalg.inv(Fe0)
        T0 = _to6(np.linalg.det(Fe0)[:, None, None]
                  * (Fe0i @ stress_old @ np.swapaxes(Fe0i, 1, 2)))

        out = _march(1, dt, p, g, F_old, F_new, Fp0, s0, T0, exact)

        bad = np.flatnonzero(~out["ok"])
        for cut in range(1, MAX_CUTS + 1):
            if bad.size == 0:
                break
            r = _march(2 ** cut, dt, p, g[bad], F_old[bad], F_new[bad],
                       Fp0[bad], s0[bad], T0[bad], exact)
            good = r["ok"]
            LAST_SOLVE["substeps"][bad[good]] = 2 ** cut
            for key in ("sigma", "Fp", "s", "T", "gd", "dWp", "dpeeq", "dgacc") + (("ddsdde",) if exact else ()):
                out[key][bad[good]] = r[key][good]
            bad = bad[~good]
            LAST_SOLVE["max_substeps"] = 2 ** cut

    if bad.size:
        raise RuntimeError("Implicit crystal plasticity did not converge at t=%g "
                           "(element %d), even with %d substeps"
                           % (t, int(bad[0]), 2 ** MAX_CUTS))

    sigma = out["sigma"]

    def first_piola(F, sig):
        return np.linalg.det(F)[:, None, None] * (
            sig @ np.swapaxes(np.linalg.inv(F), 1, 2))

    energy_new = energy_old + 0.5 * np.sum(
        (first_piola(F_old, stress_old) + first_piola(F_new, sigma))
        * (F_new - F_old), axis=(1, 2))

    state_new = np.empty_like(state_old)
    state_new[:, I_PSI] = psi
    state_new[:, I_FP] = out["Fp"].reshape(n, 9)
    state_new[:, I_GDOT] = out["gd"]
    state_new[:, I_GACC] = state_old[:, I_GACC] + out["dgacc"]
    state_new[:, I_TAUC] = out["s"]
    state_new[:, I_PEEQ] = state_old[:, I_PEEQ] + out["dpeeq"]
    state_new[:, I_WP] = state_old[:, I_WP] + out["dWp"]

    if tangent is None:
        return sigma, state_new, energy_new
    if exact:
        return sigma, state_new, energy_new, out["ddsdde"]
    with np.errstate(under="ignore"):
        D = _prisms_tangent(dt, p, g, F_new, Fp0, out["Fp"], out["s"], out["T"])
    return sigma, state_new, energy_new, D
