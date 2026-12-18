"""
vumat_dd_crystal_plasticity_hcp_implicit.py  -  implicit integration of the HCP
dislocation-density crystal plasticity model with tensile twinning
================================================================================

Port of the stress update in rho-CP DDCPHCPStressUpdate.C. Same material
contract, props and state layout as vumat_dd_crystal_plasticity_hcp.py (the
explicit version, which must sit next to this file).

Unknowns: 24 rates gd (18 slip, 6 twin) at the end of the (sub)increment.
    Fp1   = exp~(dt sum_a gd_a s_a (x) n_a) . Fp0        (Rodrigues-type formula)
    Fe    = F1 Fp1^-1 ,  sigma = Fe S Fe^T / det Fe ,  S = C : (Fe^T Fe - I)/2
    tau_a = (Fe s_a) . sigma . (Fe^-T n_a)
    slip  : rho1 = rho0 + dt |gd| f(rho0) ; back stress and resistance from rho1
    twin  : gd = gdot0_twin ((tau - tau_twin)/drag)^n_twin ; f1 = f0 + dt gd/gamma
Held fixed over a (sub)increment, from its start: lattice orientation,
reorientation, twin variant and twin drag stress (as the C++ does).

Solved by damped Newton-Raphson; a point that does not converge has its
increment halved (F linear), recursively.

Differences from DDCPHCPStressUpdate.C
  * the slip rate is ramped linearly from 0 over 0 < x < X_RAMP, because the
    C++ law jumps at x = 0 (basal: 6e-7 /s) and then has no solution there
  * backtracking line search along the Newton direction (the C++ test reverses it)
  * analytic Newton matrix with full latent hardening, any orientation
  * the variant is not re-selected inside the Newton iterations
  * C rotated by the lattice orientation; reorientation g_new = g . R
  * no consistent tangent: vumat(..., tangent=True) returns the approximate one of the C++

Tangent (optional, flag tangent=True)
  vumat(..., tangent=True) returns a 4th output ddsdde (n,6,6): the approximate tangent
  of DDCPHCPStressUpdate.C (the "Jacobian" at the end of computeQpStress), see cpp_tangent().
  Default tangent=False returns the usual 3 outputs, so the call is unchanged.
  Everything about the material (update AND tangent) is in this one file.
"""

import numpy as np

from vumat_dd_crystal_plasticity_hcp import (          # noqa: F401  (contract)
    PROPS_NAMES, STATE_NAMES, NSTATEV, STATE_OUTPUT, IDX, FAMILIES,
    FAMILY_OF_SLIP, NSLIP, NTWIN, NSYS, initial_state, direction_cosines,
    _constants, _resistance)

MATERIAL_NAME = "Dislocation-density based crystal plasticity with twinning (HCP, implicit)"

ATOL, RTOL = 1.0e-12, 1.0e-8        # max|r| <= ATOL + RTOL max|gd|
MAX_NEWTON, MAX_BACKTRACK = 30, 12
MAX_HALVINGS = 14                   # smallest sub-increment = dt / 2^14
X_RAMP = 1.0e-4                     # width of the ramp at the slip threshold
STATS = dict(deepest=0)             # deepest halving level used (diagnostic)

_PER_POINT = ("g", "s0", "m0", "Fp0", "F1", "rm0", "ri0", "B0", "km", "ki",
              "allowed", "drag")


def _evaluate(gd, k):
    """Residual and everything else that follows from the rates gd (n,24)."""
    c, p, a, dt = k["c"], k["c"]["p"], k["c"]["a"], k["dt"]
    I = np.eye(3)
    A = dt * np.einsum("cm,cmi,cmj->cij", gd, k["s0"], k["m0"])
    w = np.sqrt(0.5 * np.sum(A * A, axis=(1, 2)))
    small = w < 1.0e-8
    ws = np.where(small, 1.0, w)
    c1 = np.where(small, 1.0, np.sin(ws) / ws)
    c2 = np.where(small, 0.5, (1.0 - np.cos(ws)) / ws ** 2)
    Fp1 = (I + c1[:, None, None] * A + c2[:, None, None] * (A @ A)) @ k["Fp0"]
    Fe = k["F1"] @ np.linalg.inv(Fp1)
    g = k["g"]
    E = 0.5 * (np.swapaxes(Fe, 1, 2) @ Fe - I)
    Sc = np.einsum("ijkl,ckl->cij", c["C0"], np.swapaxes(g, 1, 2) @ E @ g)
    S = g @ Sc @ np.swapaxes(g, 1, 2)
    sigma = Fe @ S @ np.swapaxes(Fe, 1, 2) / np.linalg.det(Fe)[:, None, None]
    xs = np.einsum("cij,cmj->cmi", Fe, k["s0"])
    xm = np.einsum("cmj,cji->cmi", k["m0"], np.linalg.inv(Fe))
    tau = np.einsum("cmi,cij,cmj->cm", xs, sigma, xm)

    # slip: densities (new rate, old densities), back stress, resistance
    ag = np.abs(gd[:, :NSLIP])
    rm_raw = k["rm0"] + dt * ag * k["km"]
    ri_raw = k["ri0"] + dt * ag * k["ki"]
    rm = np.maximum(rm_raw, p["rho_min"])
    ri = np.maximum(ri_raw, p["rho_min"])
    rho = rm + ri
    agb = a["alpha"] * p["G"] * a["b"]
    sgnB = np.where(tau[:, :NSLIP] - k["B0"] >= 0.0, 1.0, -1.0)
    kb = a["k_bs1"] * agb * np.sqrt(rho) * sgnB - a["k_bs2"] * k["B0"]
    B = k["B0"] + dt * ag * kb
    Sa = _resistance(rho, c)
    te = tau[:, :NSLIP] - B
    x = np.maximum(np.abs(te) - Sa, 0.0) / a["s_t"]
    on = x > 0.0
    inner = 1.0 - x ** a["p"]
    full = a["gdot0"] * np.exp(-c["Q"] * np.sign(inner) * np.abs(inner) ** a["q"])
    ramp = np.minimum(x / X_RAMP, 1.0)
    sign = np.where(te >= 0.0, 1.0, -1.0)
    slip = np.where(on, full * ramp * sign, p["gdot_floor"])

    # twins
    over = np.maximum(tau[:, NSLIP:] - p["tau_twin"], 0.0)
    twin = np.where(k["allowed"],
                    p["gdot0_twin"] * (over / k["drag"][:, None]) ** p["n_twin"], 0.0)

    shr = np.concatenate([slip, twin], axis=1)
    return dict(r=gd - shr, shr=shr, full=full, x=x, on=on, ramp=ramp, tau=tau,
                over=over, B=B, S=Sa, rho=rho, rm=rm, ri=ri, sgnB=sgnB, kb=kb,
                free_m=rm_raw > p["rho_min"], free_i=ri_raw > p["rho_min"],
                Fp1=Fp1, sigma=sigma)


def _newton_matrix(gd, v, k):
    """J = d r / d gd, (n,24,24)."""
    c, p, a, dt = k["c"], k["c"]["p"], k["c"]["a"], k["dt"]
    n = gd.shape[0]
    agb = a["alpha"] * p["G"] * a["b"]
    g1 = gd[:, :NSLIP]
    sg = np.where(g1 >= 0.0, 1.0, -1.0)
    drho = dt * sg * (k["km"] * v["free_m"] + k["ki"] * v["free_i"])
    dtau = np.broadcast_to(-dt * k["M"], (n, NSYS, NSYS)).copy()

    # slip rows
    idx = np.arange(NSLIP)
    dB = (dt * sg * v["kb"] + dt * np.abs(g1) * a["k_bs1"] * agb * v["sgnB"]
          * 0.5 / np.sqrt(v["rho"]) * drho)
    sumA = v["rho"] @ c["A"].T
    dS = np.zeros((n, NSLIP, NSYS))
    dS[:, :, :NSLIP] = ((0.5 * agb / np.sqrt(sumA))[:, :, None] * c["A"][None]
                        * drho[:, None, :])
    dte = dtau[:, :NSLIP, :].copy()
    dte[:, idx, idx] -= dB

    on, x = v["on"], v["x"]
    xs = np.where(on, x, 1.0)
    inner = np.abs(1.0 - xs ** a["p"])
    dfull = (v["full"] * c["Q"] * a["q"] * inner ** (a["q"] - 1.0)
             * a["p"] * xs ** (a["p"] - 1.0))
    dmag = dfull * v["ramp"] + np.where(x < X_RAMP, v["full"] / X_RAMP, 0.0)
    dmag = np.where(on, dmag / a["s_t"], 0.0)          # d|rate| / d overstress
    sign = np.where(v["tau"][:, :NSLIP] - v["B"] >= 0.0, 1.0, -1.0)

    J = np.zeros((n, NSYS, NSYS))
    J[:, :NSLIP, :] = -dmag[:, :, None] * (dte - sign[:, :, None] * dS)
    # twin rows
    tw = gd.shape[1] - NTWIN
    rate = v["shr"][:, tw:]
    D = np.where(v["over"] > 0.0, p["n_twin"] * rate / np.maximum(v["over"], 1.0e-30), 0.0)
    J[:, tw:, :] = -D[:, :, None] * dtau[:, tw:, :]
    J[:, np.arange(NSYS), np.arange(NSYS)] += 1.0
    return J


def _take(k, sel):
    out = dict(k)
    for key in _PER_POINT:
        out[key] = k[key][sel]
    return out


def _norm(r):
    with np.errstate(invalid="ignore"):
        n = np.max(np.abs(r), axis=1)
    return np.where(np.isfinite(n), n, np.inf)


def _converged(gd, r):
    return _norm(r) <= ATOL + RTOL * np.max(np.abs(gd), axis=1)


def _solve(k, guess):
    gd = guess.copy()
    v = _evaluate(gd, k)
    done = _converged(gd, v["r"])
    failed = ~np.isfinite(_norm(v["r"]))
    for _ in range(MAX_NEWTON):
        act = np.flatnonzero(~done & ~failed)
        if act.size == 0:
            break
        ka = _take(k, act)
        va = _evaluate(gd[act], ka)
        J = _newton_matrix(gd[act], va, ka)
        bad = ~np.isfinite(J).all(axis=(1, 2))
        J[bad] = np.eye(NSYS)
        step = -np.linalg.solve(J, va["r"][:, :, None])[:, :, 0]
        old = np.linalg.norm(va["r"], axis=1)
        lam = np.ones(act.size)
        pending = ~bad
        trial = gd[act].copy()
        for _bt in range(MAX_BACKTRACK):
            j = np.flatnonzero(pending)
            if j.size == 0:
                break
            t = gd[act[j]] + lam[j, None] * step[j]
            vt = _evaluate(t, _take(ka, j))
            ok = np.linalg.norm(vt["r"], axis=1) < (1.0 - 1.0e-4 * lam[j]) * old[j]
            trial[j[ok]] = t[ok]
            pending[j[ok]] = False
            lam[j[~ok]] *= 0.5
        failed[act[pending | bad]] = True
        gd[act] = trial
        done[act] = _converged(gd[act], _evaluate(gd[act], ka)["r"]) & ~(pending | bad)
    return gd, done


def _increment(F0, F1, st, dt, c, M, level):
    """Advance the state rows st from F0 to F1 over dt; returns (st, sigma)."""
    STATS["deepest"] = max(STATS["deepest"], level)
    p, a = c["p"], c["a"]
    n = F0.shape[0]
    I = np.eye(3)
    incoming = st
    st = st.copy()
    g = st[:, IDX["g"]].reshape(n, 3, 3).copy()
    Fp0 = st[:, IDX["Fp"]].reshape(n, 3, 3)
    gd_old = st[:, IDX["gdot"]].copy()
    f0 = st[:, IDX["ftwin"]].copy()
    variant = st[:, IDX["variant"]].astype(int)
    if p["reorient"]:
        hit = np.flatnonzero(f0.sum(axis=1) >= p["f_reorient"])
        for i in hit:
            nrm = c["n"][NSLIP + int(np.argmax(f0[i]))]
            g[i] = g[i] @ (2.0 * np.outer(nrm, nrm) - I)
        f0[hit], variant[hit], gd_old[hit] = 0.0, -1, 0.0
        st[hit, IDX["n_reorient"]] += 1.0

    rm0, ri0 = st[:, IDX["rhom"]], st[:, IDX["rhoi"]]
    L = np.sqrt(rm0 + ri0)
    k = dict(c=c, M=M, dt=dt, g=g, Fp0=Fp0, F1=F0, rm0=rm0, ri0=ri0,
             B0=st[:, IDX["back"]],
             s0=np.einsum("cij,mj->cmi", g, c["s"]),
             m0=np.einsum("cij,mj->cmi", g, c["n"]),
             km=((a["k_mul"] - a["k_trap"]) * L - a["k_ann"] * a["R_c"] * rm0) / a["b"],
             ki=a["k_trap"] * L / a["b"] - a["k_dyn"] * ri0,
             allowed=np.ones((n, NTWIN), bool), drag=np.full(n, p["drag_twin"]))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # start of the increment: variant, drag stress, flow rule estimate
        start = _evaluate(np.zeros((n, NSYS)), k)
        tw = start["tau"][:, NSLIP:]
        ftot = f0.sum(axis=1)
        top = np.max(tw, axis=1)
        first = np.argmax(tw >= (top - 1.0e-6 * np.abs(top))[:, None], axis=1)
        variant = np.where((variant < 0) & (ftot >= 1.0e-10) & (top > 0.0), first, variant)
        k["allowed"] = (variant[:, None] < 0) | (np.arange(NTWIN)[None, :] == variant[:, None])
        gref = st[:, IDX["gamma_ref"]].copy()
        if not p["reorient"]:
            hard = np.flatnonzero((variant >= 0) & (ftot >= p["f_reorient"]))
            if hard.size:
                m = NSLIP + variant[hard]
                Ep = 0.5 * (np.swapaxes(Fp0[hard], 1, 2) @ Fp0[hard] - I)
                gbar = np.einsum("ci,cij,cj->c", k["s0"][hard, m], Ep, k["m0"][hard, m])
                gref[hard] = np.where(gref[hard] == 0.0, gbar, gref[hard])
                ratio = np.abs(gbar / gref[hard])
                k["drag"][hard] = np.maximum(p["drag_twin"] + p["twin_hard"]
                                             * (ratio ** p["twin_hard_exp"] - 1.0),
                                             p["drag_twin"])

        # first guess: the previous rates or the start flow rule, whichever is closer
        flow = _evaluate(np.zeros((n, NSYS)), k)["shr"]
        k["F1"] = F1
        better = (_norm(_evaluate(flow, k)["r"]) < _norm(_evaluate(gd_old, k)["r"]))
        gd, ok = _solve(k, np.where(better[:, None], flow, gd_old))
        v = _evaluate(gd, k)

    sigma = v["sigma"].copy()
    dslip = np.abs(gd) * dt
    dWp = np.sum(np.abs(v["tau"]) * dslip, axis=1)
    dev = sigma - (np.trace(sigma, axis1=1, axis2=2) / 3.0)[:, None, None] * I
    vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
    f1 = f0 + dt * gd[:, NSLIP:] / p["gamma_twin"]
    st[:, IDX["PEEQ"]] += np.where(vm > 1.0e-16, dWp / np.maximum(vm, 1.0e-16), dWp)
    st[:, IDX["Wp"]] += dWp
    st[:, IDX["g"]] = g.reshape(n, 9)
    st[:, IDX["Fp"]] = v["Fp1"].reshape(n, 9)
    st[:, IDX["gdot"]] = gd
    st[:, IDX["gacc"]] += dslip
    st[:, IDX["tauc"]] = v["S"]
    st[:, IDX["back"]] = v["B"]
    st[:, IDX["rhom"]] = v["rm"]
    st[:, IDX["rhoi"]] = v["ri"]
    st[:, IDX["ftwin"]] = f1
    st[:, IDX["variant"]] = variant
    st[:, IDX["gamma_ref"]] = gref
    st[:, IDX["stiffness"]] = 0.0
    st[:, IDX["x_max"]] = v["x"].max(axis=1)
    st[:, IDX["rhom_total"]] = v["rm"].sum(axis=1)
    st[:, IDX["rhoi_total"]] = v["ri"].sum(axis=1)
    st[:, IDX["ftwin_total"]] = f1.sum(axis=1)
    for i, name in enumerate(FAMILIES):
        st[:, IDX["slip_" + name]] += dslip[:, :NSLIP][:, FAMILY_OF_SLIP == i].sum(axis=1)
    st[:, IDX["slip_twin"]] += dslip[:, NSLIP:].sum(axis=1)

    bad = np.flatnonzero(~ok)
    if bad.size:
        if level >= MAX_HALVINGS:
            raise RuntimeError("Implicit update did not converge with dt/2^%d (%d points)"
                               % (MAX_HALVINGS, bad.size))
        Fm = 0.5 * (F0[bad] + F1[bad])
        part, _ = _increment(F0[bad], Fm, incoming[bad], 0.5 * dt, c, M, level + 1)
        part, sig = _increment(Fm, F1[bad], part, 0.5 * dt, c, M, level + 1)
        st[bad] = part
        sigma[bad] = sig
    return st, sigma


# ---------------------------------------------------------------------
# approximate tangent of DDCPHCPStressUpdate.C (Jacobian)
# ---------------------------------------------------------------------
# C++ (after the sub-incrementation)
#     ddpdsig_ijkl = sum_n (xs_i xm_j + xm_i xs_j)(xs_k xm_l + xm_k xs_l) * R_n * dt/4
#                  = sum_n K_n symP_n (x) symP_n ,   K_n = dt R_n
#   slip  n:  R_n = |gdot_n| p q (dF0/kT) (1 - x^p)^(q-1) x^(p-1) / s_t ,
#             x = (|tau_eff| - s_a)/s_t                (= d gdot_n / d tau_n)
#   twin  n:  R_n = n_twin gdot_n / max(tau_n - tau_twin, 1e-9)
#   symP_n = sym(xs_n (x) xm_n)  (current configuration)
#     Jacobian = [ I + C : ddpdsig ]^-1 : C                    (C = rotated stiffness)
# It maps the increment of the Cauchy stress to the strain increment and ignores the
# dependence of the rate laws on densities, back stress, twin drag and geometry (not
# consistent, but close: Newton in the FE solver converges in a few iterations). The
# solver wants an Abaqus ddsdde (Jaumann rate of Kirchhoff stress / J) = D + sigma (x) I;
# that term is added. Order 11,22,33,12,13,23, engineering shear (the solver's convention).
# Differences from the C++ line: |.|^(q-1) (the positive slope; the C++ sign preserving
# power gives a negative slope beyond x = 1); inactive systems (|tau_eff| <= s_a, twins
# below tau_twin or of a non-selected variant) give 0. The slip rate used is the actual
# one of the state, which includes the ramp at the threshold (X_RAMP).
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


def cpp_tangent(F, state, sigma, c, dt):
    """Abaqus-type 6x6 ddsdde of one point at the end of an increment.
    F: deformation gradient, state: NEW state (1-D), sigma: new Cauchy stress,
    c: the constants of _constants(props), dt: time increment."""
    p, a = c["p"], c["a"]
    I = np.eye(3)
    g = state[IDX["g"]].reshape(3, 3)
    Fe = F @ np.linalg.inv(state[IDX["Fp"]].reshape(3, 3))
    xs = (c["s"] @ g.T) @ Fe.T                                      # current configuration
    xm = (c["n"] @ g.T) @ np.linalg.inv(Fe)
    tau = np.einsum("ai,ij,aj->a", xs, sigma, xm)
    gd = np.abs(state[IDX["gdot"]])

    over = np.abs(tau[:NSLIP] - state[IDX["back"]]) - state[IDX["tauc"]]     # |tau_eff| - s_a
    x = np.maximum(over, 0.0)/a["s_t"]
    inner = np.abs(1.0 - x**a["p"])
    Rs = np.where(over > 0.0,
                  gd[:NSLIP]*a["p"]*a["q"]*c["Q"]*inner**(a["q"] - 1.0)
                  * np.maximum(x, 1.0e-12)**(a["p"] - 1.0)/a["s_t"], 0.0)
    Rt = np.where(gd[NSLIP:] > 0.0,
                  p["n_twin"]*gd[NSLIP:]/np.maximum(tau[NSLIP:] - p["tau_twin"], 1.0e-9), 0.0)
    K = dt*np.concatenate([Rs, Rt])                                 # (24,)

    SymP = 0.5*(xs[:, :, None]*xm[:, None, :] + xm[:, :, None]*xs[:, None, :])
    V = np.array([_mandel_vec(P) for P in SymP])                    # (24,6)
    S_M = (V*K[:, None]).T @ V                                      # sum K symP (x) symP
    Crot = np.einsum("ia,jb,kc,ld,abcd->ijkl", g, g, g, g, c["C0"], optimize=True)
    C_M = _mandel_mat(Crot)
    D = _from_mandel(np.linalg.solve(np.eye(6) + C_M @ S_M, C_M))   # [I + C:ddpdsig]^-1 : C
    return np.array([[D[i, j, k, l] + sigma[i, j]*I[k, l] for (k, l) in _IJ]
                     for (i, j) in _IJ])


def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old, tangent=False):
    """Returns sigma, state_new, energy_new; with tangent=True also ddsdde (n,6,6)."""
    c = _constants(props)
    P = np.einsum("ai,aj->aij", c["s"], c["n"])
    M = np.einsum("aij,ijkl,bkl->ab", P, c["C0"], 0.5 * (P + np.swapaxes(P, 1, 2)))
    state_new, sigma = _increment(F_old, F_new, state_old, dt, c, M, 0)

    def first_piola(F, sig):
        return np.linalg.det(F)[:, None, None] * (
            sig @ np.swapaxes(np.linalg.inv(F), 1, 2))

    energy_new = energy_old + 0.5 * np.sum(
        (first_piola(F_old, stress_old) + first_piola(F_new, sigma)) * (F_new - F_old),
        axis=(1, 2))
    if tangent:
        with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
            ddsdde = np.array([cpp_tangent(F_new[i], state_new[i], sigma[i], c, dt)
                               for i in range(F_new.shape[0])])
        return sigma, state_new, energy_new, ddsdde
    return sigma, state_new, energy_new
