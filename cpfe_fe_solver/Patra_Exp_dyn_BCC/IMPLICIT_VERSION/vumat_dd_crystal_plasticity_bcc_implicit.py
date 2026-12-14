"""
vumat_dd_crystal_plasticity_bcc_implicit.py  -  implicit integration of the BCC
dislocation-density crystal plasticity model
================================================================================

Port of the stress update in rho-CP DDCPStressUpdate.C. Same material contract,
props and state layout as vumat_dd_crystal_plasticity_bcc.py (the explicit
version, which must sit next to this file).

Unknowns: the 24 slip rates gd at the end of the (sub)increment.
Residual: r(gd) = gd - flow_rule(tau(gd) - B(gd), S(gd))

    Fp1    = exp~(dt sum_a gd_a s_a (x) n_a) . Fp0      (Rodrigues-type formula)
    Fe     = F1 Fp1^-1 ,  sigma = Fe S Fe^T / det Fe ,  S = C : (Fe^T Fe - I)/2
    tau_a  = (Fe s_a) . sigma . (Fe^-T n_a)
    rho1   = rho0 + dt |gd| f(rho0)                  (rate new, densities old)
    B1     = B0 + dt |gd| ( k_bs1 alpha G b sqrt(rho1) sgn(tau - B0) - k_bs2 B0 )
    S      = tau0 + k_HP/sqrt(d_grain) + alpha G b sqrt( A rho1 )

Solved by damped Newton-Raphson. A point that does not converge has its
increment halved (F interpolated linearly), recursively.

Differences from DDCPStressUpdate.C
  * line search: a plain backtracking search along the Newton direction. The
    C++ "downhill" test (sum1 = -gradient.d ; if sum1 > 0 reverse d) reverses
    a Newton direction, for which gradient.d = -2|r|^2 < 0 always
  * Newton matrix: full latent-hardening term, elastic coupling valid for any
    orientation (C++: diagonal terms only, unrotated C0)
  * the stored state is that of the converged slip rates (C++: of the last
    line-search trial)
  * convergence: max|r| <= ATOL + RTOL max|gd| (C++: weighted RMS <= tol)
  * no consistent tangent: an explicit FE driver does not use one
  * an overstress beyond s_t in the solution stops the run with an error
"""

import numpy as np

from vumat_dd_crystal_plasticity_bcc import (          # noqa: F401  (contract)
    PROPS_NAMES, STATE_NAMES, NSTATEV, NSLIP, XS_XTAL, XM_XTAL,
    I_PSI, I_FP, I_GDOT, I_GACC, I_TAUC, I_BACK, I_RHOM, I_RHOI,
    I_PEEQ, I_WP, I_RHOM_TOT, I_RHOI_TOT, STATE_OUTPUT,
    initial_state, set_orientation, moduli_at_temperature,
    direction_cosines, elastic_tensor, slip_matrix, slip_rate)

MATERIAL_NAME = "Dislocation-density based finite-strain crystal plasticity (BCC, implicit)"

# ---- solver settings -------------------------------------------------
ATOL = 1.0e-12          # [1/s]
RTOL = 1.0e-8
MAX_NEWTON = 30
MAX_BACKTRACK = 12
MAX_HALVINGS = 14       # smallest sub-increment = dt / 2^14


def _evaluate(gd, c):
    """Everything that follows from the slip rates gd (n,24) for the points in c."""
    p, dt = c["p"], c["dt"]
    I = np.eye(3)
    A = dt * np.einsum("cm,cmi,cmj->cij", gd, c["s0"], c["m0"])
    w = np.sqrt(0.5 * np.sum(A * A, axis=(1, 2)))
    small = w < 1.0e-8
    ws = np.where(small, 1.0, w)
    c1 = np.where(small, 1.0, np.sin(ws) / ws)
    c2 = np.where(small, 0.5, (1.0 - np.cos(ws)) / ws ** 2)
    dFp = I + c1[:, None, None] * A + c2[:, None, None] * (A @ A)
    Fp1 = dFp @ c["Fp0"]
    Fe = c["F1"] @ np.linalg.inv(Fp1)
    Fei = np.linalg.inv(Fe)
    g = c["g"]
    E = 0.5 * (np.swapaxes(Fe, 1, 2) @ Fe - I)
    Sc = np.einsum("ijkl,ckl->cij", c["C0"], np.swapaxes(g, 1, 2) @ E @ g)
    S = g @ Sc @ np.swapaxes(g, 1, 2)
    sigma = Fe @ S @ np.swapaxes(Fe, 1, 2) / np.linalg.det(Fe)[:, None, None]
    xs = np.einsum("cij,cmj->cmi", Fe, c["s0"])
    xm = np.einsum("cmj,cji->cmi", c["m0"], Fei)
    tau = np.einsum("cmi,cij,cmj->cm", xs, sigma, xm)

    # densities: rate at the end, densities at the start
    ag = np.abs(gd)
    rm_raw = c["rm0"] + dt * ag * c["km"]
    ri_raw = c["ri0"] + dt * ag * c["ki"]
    rm = np.maximum(rm_raw, p["rho_min"])
    ri = np.maximum(ri_raw, p["rho_min"])
    rho = rm + ri

    agb = p["alpha"] * p["G"] * p["b"]
    sgnB = np.where(tau - c["B0"] >= 0.0, 1.0, -1.0)
    kb = p["k_bs1"] * agb * np.sqrt(rho) * sgnB - p["k_bs2"] * c["B0"]
    B = c["B0"] + dt * ag * kb
    sumA = rho @ c["A"].T
    Sa = p["tau0"] + p["k_HP"] / np.sqrt(p["d_grain"]) + agb * np.sqrt(sumA)

    shr = slip_rate(tau - B, Sa, p)
    return dict(r=gd - shr, shr=shr, tau=tau, B=B, S=Sa, sumA=sumA, rho=rho,
                rm=rm, ri=ri, free_m=rm_raw > p["rho_min"],
                free_i=ri_raw > p["rho_min"], sgnB=sgnB, kb=kb,
                Fp1=Fp1, sigma=sigma)


def _newton_matrix(gd, v, c):
    """J = d r / d gd, (n,24,24)."""
    p, dt = c["p"], c["dt"]
    agb = p["alpha"] * p["G"] * p["b"]
    sg = np.where(gd >= 0.0, 1.0, -1.0)
    drho = dt * sg * (c["km"] * v["free_m"] + c["ki"] * v["free_i"])   # d rho_b / d gd_b

    dB = (dt * sg * v["kb"]
          + dt * np.abs(gd) * p["k_bs1"] * agb * v["sgnB"]
          * 0.5 / np.sqrt(v["rho"]) * drho)                            # diagonal
    dS = (0.5 * agb / np.sqrt(v["sumA"]))[:, :, None] * c["A"][None] * drho[:, None, :]
    dtau_minus_dB = -dt * np.broadcast_to(c["M"], dS.shape).copy()
    idx = np.arange(NSLIP)
    dtau_minus_dB[:, idx, idx] -= dB

    te = v["tau"] - v["B"]
    x = np.maximum(np.abs(te) - v["S"], 0.0) / p["s_t"]
    on = x > 0.0
    xs = np.where(on, x, 1.0)
    Q = p["c_dF"] * p["G"] * p["b"] ** 3 / (p["k_B"] * p["temp"])
    k = np.where(on, Q * p["q"] * p["p"] * np.abs(1.0 - xs ** p["p"]) ** (p["q"] - 1.0)
                 * xs ** (p["p"] - 1.0) / p["s_t"], 0.0)
    J = -(k[:, :, None] * (np.abs(v["shr"])[:, :, None] * dtau_minus_dB
                           - v["shr"][:, :, None] * dS))
    J[:, idx, idx] += 1.0
    return J


def _take(c, sel):
    """Restrict the per-point arrays of c to the points sel."""
    out = dict(c)
    for key in ("s0", "m0", "g", "Fp0", "F1", "rm0", "ri0", "B0", "km", "ki"):
        out[key] = c[key][sel]
    return out


def _norm(r):
    with np.errstate(invalid="ignore"):
        n = np.max(np.abs(r), axis=1)
    return np.where(np.isfinite(n), n, np.inf)


def _solve(c, guess):
    """Damped Newton for all points of c. Returns gd and a converged mask."""
    gd = guess.copy()
    v = _evaluate(gd, c)
    err = _norm(v["r"])
    done = err <= ATOL + RTOL * np.max(np.abs(gd), axis=1)
    failed = ~np.isfinite(err)
    for _ in range(MAX_NEWTON):
        act = np.flatnonzero(~done & ~failed)
        if act.size == 0:
            break
        ca = _take(c, act)
        va = _evaluate(gd[act], ca)
        J = _newton_matrix(gd[act], va, ca)
        bad = ~np.isfinite(J).all(axis=(1, 2))
        J[bad] = np.eye(NSLIP)
        step = -np.linalg.solve(J, va["r"][:, :, None])[:, :, 0]
        old = np.linalg.norm(va["r"], axis=1)
        lam = np.ones(act.size)
        pending = ~bad
        trial = gd[act].copy()
        for _bt in range(MAX_BACKTRACK):
            k = np.flatnonzero(pending)
            if k.size == 0:
                break
            t = gd[act[k]] + lam[k, None] * step[k]
            vt = _evaluate(t, _take(ca, k))
            with np.errstate(invalid="ignore", over="ignore"):
                ok = np.linalg.norm(vt["r"], axis=1) < (1.0 - 1.0e-4 * lam[k]) * old[k]
            trial[k[ok]] = t[ok]
            pending[k[ok]] = False
            lam[k[~ok]] *= 0.5
        failed[act[pending | bad]] = True
        gd[act] = trial
        vn = _evaluate(gd[act], ca)
        done[act] = _norm(vn["r"]) <= ATOL + RTOL * np.max(np.abs(gd[act]), axis=1)
        done[act[pending | bad]] = False
    return gd, done


def _increment(F0, F1, hist, dt, base, level):
    """Advance the history of a set of points from F0 to F1 over dt."""
    p = base["p"]
    n = F0.shape[0]
    b = p["b"]
    H = slip_matrix(1.0, p["h_lat"])
    L = np.sqrt((hist["rm"] + hist["ri"]) @ H.T)
    c = dict(base, dt=dt, F1=F1, g=hist["g"], Fp0=hist["Fp"], rm0=hist["rm"],
             ri0=hist["ri"], B0=hist["B"],
             s0=np.einsum("cij,mj->cmi", hist["g"], XS_XTAL),
             m0=np.einsum("cij,mj->cmi", hist["g"], XM_XTAL),
             km=((p["k_mul"] - p["k_trap"]) * L - p["k_ann"] * p["R_c"] * hist["rm"]) / b,
             ki=p["k_trap"] * L / b - p["k_dyn"] * hist["ri"])

    # first estimate (as the C++): flow rule at the start of the increment
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        start = _evaluate(np.zeros((n, NSLIP)), dict(c, F1=F0))
        guess = slip_rate(start["tau"] - hist["B"], start["S"], p)
        gd, ok = _solve(c, guess)
        v = _evaluate(gd, c)

    new = {k: hist[k].copy() for k in hist}
    good = np.flatnonzero(ok)
    if good.size:
        over = np.max(np.abs(v["tau"][good] - v["B"][good]) - v["S"][good])
        if over > p["s_t"]:
            raise RuntimeError("Overstress %.4g exceeds s_t = %.4g" % (over, p["s_t"]))
    new["Fp"][good] = v["Fp1"][good]
    new["rm"][good] = v["rm"][good]
    new["ri"][good] = v["ri"][good]
    new["B"][good] = v["B"][good]
    new["gd"][good] = gd[good]
    new["S"][good] = v["S"][good]
    new["sigma"][good] = v["sigma"][good]
    new["gacc"][good] += np.abs(gd[good]) * dt
    dWp = np.sum(np.abs(v["tau"][good] * gd[good]) * dt, axis=1)
    sig = v["sigma"][good]
    dev = sig - (np.trace(sig, axis1=1, axis2=2) / 3.0)[:, None, None] * np.eye(3)
    vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
    new["Wp"][good] += dWp
    new["peeq"][good] += np.where(vm > 1.0e-16, dWp / np.maximum(vm, 1.0e-16), dWp)

    bad = np.flatnonzero(~ok)
    if bad.size:
        if level >= MAX_HALVINGS:
            raise RuntimeError("Implicit update did not converge with dt/2^%d "
                               "(%d points)" % (MAX_HALVINGS, bad.size))
        part = {k: hist[k][bad] for k in hist}
        Fm = 0.5 * (F0[bad] + F1[bad])
        part = _increment(F0[bad], Fm, part, 0.5 * dt, base, level + 1)
        part = _increment(Fm, F1[bad], part, 0.5 * dt, base, level + 1)
        for k in new:
            new[k][bad] = part[k]
    return new


def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old):
    p = moduli_at_temperature(dict(zip(PROPS_NAMES, props)))
    n = F_new.shape[0]
    C0 = elastic_tensor(p["C11"], p["C12"], p["C44"])
    # d tau_a / d gd_b = -dt M_ab (independent of the orientation)
    P0 = np.einsum("mi,mj->mij", XS_XTAL, XM_XTAL)
    M = np.einsum("aij,ijkl,bkl->ab", P0, C0, 0.5 * (P0 + np.swapaxes(P0, 1, 2)))
    base = dict(p=p, C0=C0, M=M, A=slip_matrix(p["A_self"], p["A_lat"]))

    hist = dict(g=direction_cosines(state_old[:, I_PSI]),
                Fp=state_old[:, I_FP].reshape(n, 3, 3),
                gd=state_old[:, I_GDOT], gacc=state_old[:, I_GACC],
                S=state_old[:, I_TAUC], B=state_old[:, I_BACK],
                rm=state_old[:, I_RHOM], ri=state_old[:, I_RHOI],
                peeq=state_old[:, I_PEEQ], Wp=state_old[:, I_WP],
                sigma=stress_old)
    new = _increment(F_old, F_new, hist, dt, base, 0)
    sigma = new["sigma"]

    def first_piola(F, sig):
        return np.linalg.det(F)[:, None, None] * (
            sig @ np.swapaxes(np.linalg.inv(F), 1, 2))

    energy_new = energy_old + 0.5 * np.sum(
        (first_piola(F_old, stress_old) + first_piola(F_new, sigma)) * (F_new - F_old),
        axis=(1, 2))

    state_new = np.empty_like(state_old)
    state_new[:, I_PSI] = state_old[:, I_PSI]
    state_new[:, I_FP] = new["Fp"].reshape(n, 9)
    state_new[:, I_GDOT] = new["gd"]
    state_new[:, I_GACC] = new["gacc"]
    state_new[:, I_TAUC] = new["S"]
    state_new[:, I_BACK] = new["B"]
    state_new[:, I_RHOM] = new["rm"]
    state_new[:, I_RHOI] = new["ri"]
    state_new[:, I_PEEQ] = new["peeq"]
    state_new[:, I_WP] = new["Wp"]
    state_new[:, I_RHOM_TOT] = new["rm"].sum(axis=1)
    state_new[:, I_RHOI_TOT] = new["ri"].sum(axis=1)
    return sigma, state_new, energy_new
