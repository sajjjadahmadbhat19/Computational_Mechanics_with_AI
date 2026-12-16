"""
DISLOCATION-DENSITY CRYSTAL PLASTICITY in the solver's umat contract. The equations and
constants are those of vumat_dd_crystal_plasticity.py, which is imported unchanged.

umat_dd   backward Euler in the slip increments (implicit solve for the 12 systems).
          Use this one. It is what makes increments of seconds possible; the
          explicit update of the vumat needs dt <= about 0.004 s at 1e-3 1/s.

statev (88): same layout as the vumat (see dd.STATE_NAMES):
             Euler angles 0:3, Fp 3:12, gdot 12:24, gacc 24:36, tauc 36:48,
             back stress 48:60, rho_mobile 60:72, rho_immobile 72:84,
             PEEQ 84, Wp 85, rho_m_total 86, rho_i_total 87

What is implicit and what is not (all of it tends to the vumat as dt -> 0):
  * slip increments dg_a, plastic deformation Fp, elastic stress   : implicit
  * back stress                                                    : implicit in |dg_a|
  * slip resistance (Taylor) and the back-stress source term       : densities at the
    START of the increment (as in the Fortran)
  * mobile / immobile densities                                    : updated after the solve
    with the new rates, old densities (as in the Fortran)
  Because the densities are lagged, an increment is rejected (MaterialError, so the
  solver cuts dt) when a density would change by more than DRHO_MAX. This is the
  accuracy control of the DD update, the way DG_MAX is for the slip.

Unknowns of the local problem: the effective stress theta_a = tau_a - B_a (signed),
a well scaled quantity in MPa. The flow rule gives dg_a = dt gdot(theta_a, S_a),
the resolved shear stress and the back stress follow from dg, and the residual is
r_a = theta_a - (tau_a(dg) - B_a(dg_a)).

TANGENT. The umat returns the tangent of the C++ code (DDCPStressUpdate.C, the block that
fills _Jacobian_mult):  D = [I + dt C : d(Dp)/d(sigma)]^-1 : C , with
    d(Dp)/d(sigma) = sum_a  P_a (x) P_a  dt dgdot_a/dtau_eff ,
    P_a = sym(s_a (x) n_a) in the current configuration (s_a = Fe s0_a, n_a = n0_a Fe^-1),
and C the rotated elastic stiffness. It is built from the converged state, without any
extra material call, so the solver no longer perturbs F numerically (10 calls -> 1 call
per Gauss point). The hardening variables are frozen in it, so it is an approximate
tangent: expect fast but not quadratic Newton convergence.

Below the activation threshold the vumat returns the constant gdot_floor, which makes
the rate law discontinuous at |theta| = S. Here the rate decays smoothly below the
threshold (C_REG), which removes the jump and is invisible in the results.
"""
import numpy as np
import vumat_dd_crystal_plasticity as dd
from material import MaterialError, I3

DG_MAX = 0.02        # largest slip increment per system in one time step
DRHO_MAX = 0.25      # largest relative density change per system in one time step
C_REG = 0.05         # [stress unit] decay length of the rate law below the threshold
STEP_FRAC = 0.05     # largest Newton change of theta, as a fraction of s_t
CPP_TANGENT = True   # True: tangent of DDCPStressUpdate.C; False: None (solver perturbs F numerically)


def dd_material(props):
    """props: dict with the names in dd.PROPS_NAMES -> (umat, props, statev0)."""
    arr = np.array([props[k] for k in dd.PROPS_NAMES], dtype=float)
    barrier = props["c_dF"]*props["G"]*props["b"]**3/(props["k_B"]*props["temp"])
    p = dict(props, array=arr,
             C0=dd.elastic_tensor(props["C11"], props["C12"], props["C44"]),
             barrier=barrier, gthr=props["gdot0"]*np.exp(-barrier))
    return (umat_dd, p, dd.initial_state(1, arr)[0])


def umat_dd(F_old, F_new, statev, props, time, dtime):
    with np.errstate(under="ignore"):
        return _implicit(F_new, statev, props, dtime)


def _rate(theta, S, p):
    """Slip rate gdot(theta, S) and its derivative w.r.t. theta (both >= 0 in |.|)."""
    q, pp, st, bar = p["q"], p["p"], p["s_t"], p["barrier"]
    over = np.abs(theta) - S
    xr = over/st
    x = np.clip(xr, 0.0, 1.0)
    inner = 1.0 - x**pp
    ra = p["gdot0"]*np.exp(-bar*inner**q)
    dra = np.where(xr >= 1.0, 0.0,
                   ra*bar*q*pp*inner**(q - 1.0)*np.maximum(x, 1e-8)**(pp - 1.0)/st)
    e = np.exp(np.minimum(over, 0.0)/C_REG)
    rb = p["gthr"]*e                                   # smooth decay below threshold
    sgn = np.where(theta >= 0.0, 1.0, -1.0)
    act = over > 0.0
    return sgn*np.where(act, ra, rb), np.where(act, dra, rb/C_REG)


def _inverse_rate(gd, S, p):
    """theta that gives slip rate gd (active branch). Returns (ok, theta)."""
    u = -np.log(np.maximum(np.abs(gd), 1e-300)/p["gdot0"])/p["barrier"]
    ok = (u > 0.0) & (u < 1.0)
    x = (1.0 - np.clip(u, 0.0, 1.0)**(1.0/p["q"]))**(1.0/p["p"])
    return ok, np.sign(gd)*(S + p["s_t"]*x)


# ---- tangent of the C++ code ---------------------------------------------------
# Voigt maps of the C++ (forth_to_Voigt / Voigt_to_forth): order 11 22 33 23 13 12
_VI = np.array([0, 1, 2, 1, 0, 0]); _VJ = np.array([0, 1, 2, 2, 2, 1])
_IA = np.zeros((3, 3), dtype=int)
for _a, (_i, _j) in enumerate(zip(_VI, _VJ)):
    _IA[_i, _j] = _IA[_j, _i] = _a
_SH = np.where(_IA >= 3, 0.5, 1.0)
_ISYM = 0.5*(np.einsum("ik,jl->ijkl", I3, I3) + np.einsum("il,jk->ijkl", I3, I3))
_ABAQUS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]    # order of ddsdde


def _forth_to_voigt(a):
    return a[_VI[:, None], _VJ[:, None], _VI[None, :], _VJ[None, :]]


def _voigt_to_forth(b):
    return b[_IA[:, :, None, None], _IA[None, None, :, :]]*_SH[:, :, None, None]*_SH[None, None, :, :]


def cpp_tangent(Fe, s, m, Crot, ddg):
    """Tangent of DDCPStressUpdate.C as a (6,6) ddsdde (11,22,33,12,13,23).
    Fe: elastic F; s, m: (12,3) slip directions / normals (initial lab frame);
    Crot: (3,3,3,3) rotated stiffness; ddg: dt * d|gdot_a| / d tau_eff_a."""
    xs = s @ Fe.T                                   # current slip directions
    xm = m @ np.linalg.inv(Fe)                      # current slip plane normals
    Pc = 0.5*(xs[:, :, None]*xm[:, None, :] + xm[:, :, None]*xs[:, None, :])
    ddp = np.einsum("a,aij,akl->ijkl", ddg, Pc, Pc)             # d(Dp dt)/d sigma
    a6 = np.einsum("ijmn,mnkl->ijkl", Crot, ddp) + _ISYM        # I + dt C : dDp/dsig
    a6 = _voigt_to_forth(np.linalg.inv(_forth_to_voigt(a6)))
    D4 = np.einsum("ijmn,mnkl->ijkl", a6, Crot)
    return np.array([[D4[i, j, k, l] for k, l in _ABAQUS] for i, j in _ABAQUS])


def _implicit(F, statev, p, dt):
    C0, k2 = p["C0"], p["k_bs2"]
    g = dd.direction_cosines(statev[None, dd.I_PSI])[0]
    s = dd.XS_XTAL @ g.T; m = dd.XM_XTAL @ g.T              # (12,3) lab frame
    P = s[:, :, None]*m[:, None, :]                          # Schmid tensors
    Psym = 0.5*(P + P.transpose(0, 2, 1)).reshape(12, 9)
    Fp0 = statev[dd.I_FP].reshape(3, 3)
    PFp0 = P @ Fp0
    Crot = np.einsum("ia,jb,kc,ld,abcd->ijkl", g, g, g, g, C0, optimize=True).reshape(9, 9)

    # state at the start of the increment
    B0 = statev[dd.I_BACK]
    rm0 = statev[dd.I_RHOM]; ri0 = statev[dd.I_RHOI]; rho0 = rm0 + ri0
    S = dd.slip_resistance(rho0[None], p)[0]                 # slip resistance (old rho)
    hB = p["k_bs1"]*p["alpha"]*p["G"]*p["b"]*np.sqrt(rho0)   # back stress source

    def evaluate(th):
        gd, dgd = _rate(th, S, p)
        dg = dt*gd
        if np.max(np.abs(dg)) > 0.5:                         # absurd trial iterate
            return None
        sgn = np.where(th >= 0.0, 1.0, -1.0)
        adg = np.abs(dg)
        B = (B0 + hB*sgn*adg)/(1.0 + k2*adg)                 # backward Euler back stress
        Fp = Fp0 + np.tensordot(dg, PFp0, 1)
        detFp = np.linalg.det(Fp)
        if not (detFp > 0 and np.isfinite(detFp)):
            return None
        Fp = Fp/np.cbrt(detFp)
        Fpinv = np.linalg.inv(Fp)
        Fe = F @ Fpinv
        E = 0.5*(Fe.T @ Fe - I3)
        Sx = (Crot @ E.ravel()).reshape(3, 3)                # 2nd PK
        tau = np.sum((s @ Sx)*m, axis=1)
        return th - (tau - B), dg, dt*dgd, sgn, adg, B, Fp, Fpinv, Fe, Sx, tau

    # --- starting point: previous rates where slipping, elastic trial otherwise
    cur = evaluate(np.zeros(12))
    trial = cur[10] - B0
    th = np.clip(trial, -0.98*S, 0.98*S)
    ok, th_prev = _inverse_rate(statev[dd.I_GDOT], S, p)
    th = np.where(ok, th_prev, th)
    cur = evaluate(th)
    tol = 1e-9*max(S.max(), 1.0)
    cap = STEP_FRAC*p["s_t"]

    for it in range(100):
        if cur is None:
            raise MaterialError("DD crystal plasticity: invalid plastic deformation")
        r, dg, ddg, sgn, adg, B, Fp, Fpinv, Fe, Sx, tau = cur
        if np.max(np.abs(r)) < tol:
            break
        # Jacobian dr/dtheta (the small det(Fp) correction is left out)
        dFe = -Fe @ (PFp0 @ Fpinv)                           # (12,3,3) d Fe / d dg_b
        dE = Fe.T @ dFe
        dE = 0.5*(dE + dE.transpose(0, 2, 1)).reshape(12, 9)
        dtau = Psym @ Crot @ dE.T                            # (12,12) d tau_a / d dg_b
        dB = (hB*sgn - k2*B0)/(1.0 + k2*adg)**2*sgn*ddg      # d B_a / d theta_a
        J = np.eye(12) - dtau*ddg[None, :] + np.diag(dB)
        dth = np.clip(np.linalg.solve(J, -r), -cap, cap)
        step = 1.0
        for _ in range(40):
            trial = evaluate(th + step*dth)
            if trial is not None and np.linalg.norm(trial[0]) < (1 - 1e-4*step)*np.linalg.norm(r):
                break
            step *= 0.5
        else:
            raise MaterialError("DD crystal plasticity: line search failed")
        th, cur = th + step*dth, trial
    else:
        raise MaterialError("DD crystal plasticity: local Newton did not converge")

    if np.max(np.abs(dg)) > DG_MAX:
        raise MaterialError("DD crystal plasticity: slip increment too large")

    # densities: new rates, old densities (as the vumat)
    rm1, ri1 = dd.update_densities(rm0[None], ri0[None], (dg/dt)[None], dt, p)
    rm1, ri1 = rm1[0], ri1[0]
    if max(np.max(np.abs(rm1 - rm0)/rm0), np.max(np.abs(ri1 - ri0)/ri0)) > DRHO_MAX:
        raise MaterialError("DD crystal plasticity: density change too large")

    sigma = Fe @ Sx @ Fe.T/np.linalg.det(Fe)
    dWp = np.sum(np.abs(tau*dg))
    dev = sigma - np.trace(sigma)/3*I3
    vm = np.sqrt(1.5*np.sum(dev*dev))
    new = statev.copy()
    new[dd.I_FP] = Fp.ravel()
    new[dd.I_GDOT] = dg/dt
    new[dd.I_GACC] = statev[dd.I_GACC] + np.abs(dg)
    new[dd.I_TAUC] = S
    new[dd.I_BACK] = B
    new[dd.I_RHOM] = rm1
    new[dd.I_RHOI] = ri1
    new[dd.I_RHOM_TOT] = rm1.sum()
    new[dd.I_RHOI_TOT] = ri1.sum()
    new[dd.I_PEEQ] = statev[dd.I_PEEQ] + (dWp/vm if vm > 1e-16 else dWp)
    new[dd.I_WP] = statev[dd.I_WP] + dWp
    ddsdde = cpp_tangent(Fe, s, m, Crot.reshape(3, 3, 3, 3), ddg) if CPP_TANGENT else None
    return sigma, new, ddsdde
