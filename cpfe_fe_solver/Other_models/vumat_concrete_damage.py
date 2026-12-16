"""Finite-strain driver adapter for the supplied Lee-Fenves-type UMAT.

This is a Python material module for exp_quasistatic_tension_driver.py.

Source model
------------
The local constitutive equations are ported from the supplied Fortran UMAT:
- isotropic elastic predictor in effective stress;
- principal-stress yield function with the source's alpha/beta/gamma terms;
- non-associated flow potential with eccentricity and dilation angle;
- separate tensile/compressive plastic strain measures;
- the source's piecewise tensile/compressive strength and damage laws.

Important adaptation
--------------------
The Fortran UMAT is a small-strain update driven by DSTRAN. This adapter uses
an objective corotational logarithmic-strain increment obtained from the
relative deformation gradient F_new @ inv(F_old). The source's small-strain update is performed in the pre-increment spatial
frame using the logarithmic stretch increment, and the updated stress is then
transported to the new spatial frame with the incremental polar rotation.

The supplied Fortran file also contained debugging statements that overwrite
the trial stress, reset history variables, and unconditionally call XIT.
Those are intentionally not reproduced. The UMAT's consistent tangent is
not required by this explicit driver and is therefore omitted.

Properties (same order as PROPS(1:12) in the Fortran)
-----------------------------------------------------
1  E          Young's modulus
2  nu         Poisson's ratio
3  fco        compressive strength parameter
4  fto        tensile strength parameter
5  fb_fc      biaxial/uniaxial compressive strength ratio
6  ecc        eccentricity
7  omega_deg  dilation angle in degrees
8  pkc        source yield-surface parameter
9  unused9    read nowhere in the source
10 unused10   read nowhere in the source
11 rec_c      read but not used in the source
12 rec_t      read but not used in the source

State variables
---------------
ep_t, ep_c, damage

All quantities must use a consistent unit system. The driver's concrete
example is intended for mm-N-s-MPa units.
"""

from __future__ import annotations

import numpy as np

MATERIAL_NAME = "Lee-Fenves-type concrete plastic-damage (corotational explicit)"

PROPS_NAMES = (
    "E", "nu", "fco", "fto", "fb_fc", "ecc", "omega_deg", "pkc",
    "unused9", "unused10", "rec_c", "rec_t",
)

STATE_NAMES = ("ep_t", "ep_c", "damage")
STATE_OUTPUT = ("ep_t", "ep_c", "damage")
NSTATEV = len(STATE_NAMES)

_TOL = 1.0e-6
_TOL2 = 10.0
_MAX_LOCAL_ITER = 80


def _unpack_props(props):
    p = dict(zip(PROPS_NAMES, np.asarray(props, dtype=float)))
    E, nu = p["E"], p["nu"]
    if not np.isfinite(list(p.values())).all():
        raise ValueError("Concrete material properties must all be finite.")
    if E <= 0.0 or not (-1.0 < nu < 0.5):
        raise ValueError("Require E > 0 and -1 < nu < 0.5.")
    if p["fco"] <= 0.0 or p["fto"] <= 0.0:
        raise ValueError("Require fco > 0 and fto > 0.")
    if abs(2.0 * p["fb_fc"] - 1.0) < 1.0e-12:
        raise ValueError("fb_fc = 0.5 makes the source alpha parameter singular.")
    if abs(2.0 * p["pkc"] - 1.0) < 1.0e-12:
        raise ValueError("pkc = 0.5 makes the source gamma parameter singular.")
    if p["ecc"] <= 0.0:
        raise ValueError("Require ecc > 0 for a regularized flow potential.")
    if not (0.0 < p["omega_deg"] < 89.0):
        raise ValueError("Require 0 < omega_deg < 89 degrees.")
    pbb = 0.002 - p["fco"] / E
    if pbb <= 0.0:
        raise ValueError(
            "The source compression law requires 0.002 - fco/E > 0; "
            "check E and fco."
        )
    return p


def initial_state(nblock, props):
    """Initial state: zero tensile/compressive plastic strain and damage."""
    _unpack_props(props)
    return np.zeros((int(nblock), NSTATEV), dtype=float)


def _elastic_constants(E, nu):
    G = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    # Compliance relating principal normal stress to principal normal strain.
    Cn = np.full((3, 3), -nu / E, dtype=float)
    np.fill_diagonal(Cn, 1.0 / E)
    return G, lam, Cn


def _strength_damage_law(ep_c, ep_t, p):
    """Faithful piecewise translation of the Fortran KAXIALY routine."""
    E, fco, fto = p["E"], p["fco"], p["fto"]
    pbb = 0.002 - fco / E
    pcc = 0.01
    faci = 100.0

    # Compression: effective strength fc_eff, nominal strength fc,
    # derivative hc_eff = d(fc_eff)/d(ep_c), and damage dc.
    if abs(ep_c) < _TOL / (_TOL2 ** 5):
        fc_eff = 0.4 * fco
        hc_eff = E * faci
        dc = 0.0
    elif ep_c < pbb:
        paa = ep_c / pbb
        fc_eff = (
            0.4
            + (0.6 - 0.01) * paa**3
            + (0.01 - 0.6) * 3.0 * paa**2
            + (0.6 * 3.0 - 0.01 * 2.0) * paa
        ) * fco
        hc_eff = (
            (0.6 - 0.01) * 3.0 * paa**2
            + (0.01 - 0.6) * 6.0 * paa
            + (0.6 * 3.0 - 0.01 * 2.0)
        ) * fco / pbb
        dc = 0.0
    elif ep_c < 5.0 * pbb:
        paa = ep_c / pbb
        fc_eff = (1.0 + 0.01 * (paa - 1.0)) * fco
        fc = (1.0 - 0.95 / 4.0 * (paa - 1.0)) * fco
        hc_eff = 0.01 * fco / pbb
        dc = 1.0 - fc / fc_eff
    else:
        paa = ep_c / pbb
        fc_eff = (1.0 + 0.01 * (paa - 1.0)) * fco
        fc = 0.05 * fco
        hc_eff = 0.01 * fco / pbb
        dc = 1.0 - fc / fc_eff

    # Tension: effective strength ft_eff, nominal strength ft,
    # derivative ht_eff = d(ft_eff)/d(ep_t), and damage dt.
    if abs(ep_t) < _TOL / (_TOL2 ** 5):
        ft_eff = fto
        ht_eff = E * faci
        dt = 0.0
    elif ep_t < pcc * 0.9:
        ft_eff = fto + 0.01 * fco / pbb * ep_t
        ft = fto * (pcc - ep_t) / pcc
        ht_eff = 0.01 * fco / pbb
        dt = 1.0 - ft / ft_eff
    else:
        ft_eff = fto + 0.01 * fco / pbb * ep_t
        ft = 0.1 * fto
        ht_eff = 0.01 * fco / pbb
        dt = 1.0 - ft / ft_eff

    if fc_eff <= 0.0 or ft_eff <= 0.0:
        raise RuntimeError("Concrete hardening law produced a non-positive effective strength.")
    return fc_eff, ft_eff, hc_eff, ht_eff, float(np.clip(dc, 0.0, 1.0)), float(np.clip(dt, 0.0, 1.0))


def _yield_parameters(p):
    fb_fc = p["fb_fc"]
    alpha = (fb_fc - 1.0) / (2.0 * fb_fc - 1.0)
    gamma = 3.0 * (1.0 - p["pkc"]) / (2.0 * p["pkc"] - 1.0)
    tan_omega = np.tan(np.deg2rad(p["omega_deg"]))
    return alpha, gamma, tan_omega


def _invariants_and_flow(sigma_pr, p, tan_omega):
    """Return I1, J2, flow vector m, h=(h_t,h_c), and its derivatives."""
    s = np.asarray(sigma_pr, dtype=float)
    I1 = float(np.sum(s))
    dev = s - I1 / 3.0
    J2 = 0.5 * float(np.dot(dev, dev))
    root = np.sqrt((p["ecc"] * p["fto"] * tan_omega) ** 2 + 3.0 * J2)
    if root <= np.finfo(float).tiny:
        raise FloatingPointError("Singular concrete flow potential; check ecc and omega_deg.")
    m = tan_omega / 3.0 + 1.5 * dev / root

    sabs = float(np.sum(np.abs(s)))
    if sabs <= 1.0e-14:
        r = 0.5
        dr = np.zeros(3)
    else:
        r = (I1 + sabs) / (2.0 * sabs)
        signs = np.where(s < 0.0, -1.0, 1.0)
        dr = (sabs - I1 * signs) / (2.0 * sabs**2)
    h = np.array([r * m[0], (r - 1.0) * m[2]])

    D = np.eye(3) - np.ones((3, 3)) / 3.0
    dm_ds = 1.5 * D / root - 2.25 * np.outer(dev, dev) / root**3
    dh_ds = np.vstack((dr * m[0] + r * dm_ds[0, :],
                       dr * m[2] + (r - 1.0) * dm_ds[2, :]))
    return I1, J2, dev, m, h, dm_ds, dh_ds


def _yield_value_and_derivatives(sigma_pr, ep_t, ep_c, p):
    """The source's principal-stress yield function and hardening derivatives."""
    alpha, gamma, tan_omega = _yield_parameters(p)
    fc_eff, ft_eff, hc_eff, ht_eff, _, _ = _strength_damage_law(ep_c, ep_t, p)
    I1, J2, dev, m, h, dm_ds, dh_ds = _invariants_and_flow(sigma_pr, p, tan_omega)
    q = np.sqrt(max(0.0, 3.0 * J2))
    sig1 = float(sigma_pr[0])
    beta = fc_eff / ft_eff * (1.0 - alpha) - (1.0 + alpha)

    if sig1 >= 0.0:
        branch_term = beta * sig1
        df_ds = (alpha + (1.5 * dev / q if q > 1.0e-14 else 0.0)
                 + beta * np.array([1.0, 0.0, 0.0])) / (1.0 - alpha)
        df_dep_t = -ht_eff * fc_eff / ft_eff**2 * sig1
        df_dep_c = hc_eff / ft_eff * sig1 - hc_eff
    else:
        branch_term = gamma * sig1
        df_ds = (alpha + (1.5 * dev / q if q > 1.0e-14 else 0.0)
                 + gamma * np.array([1.0, 0.0, 0.0])) / (1.0 - alpha)
        df_dep_t = 0.0
        df_dep_c = -hc_eff

    f = (alpha * I1 + q + branch_term) / (1.0 - alpha) - fc_eff
    df_dk = np.array([df_dep_t, df_dep_c])
    return f, df_ds, df_dk, (fc_eff, ft_eff, hc_eff, ht_eff), (m, h, dm_ds, dh_ds)


def _local_residual(x, ep_t_old, ep_c_old, e_trial, Cn, p):
    sigma_pr = x[:3]
    ep_t, ep_c, lam_pl = x[3], x[4], x[5]
    f, _, _, _, flow = _yield_value_and_derivatives(sigma_pr, ep_t, ep_c, p)
    m, h, _, _ = flow
    r = np.empty(6)
    r[:3] = Cn @ sigma_pr - e_trial + lam_pl * m
    r[3] = ep_t - ep_t_old - lam_pl * h[0]
    r[4] = ep_c - ep_c_old - lam_pl * h[1]
    r[5] = f
    return r


def _local_jacobian(x, Cn, p):
    sigma_pr = x[:3]
    ep_t, ep_c, lam_pl = x[3], x[4], x[5]
    f, df_ds, df_dk, _, flow = _yield_value_and_derivatives(sigma_pr, ep_t, ep_c, p)
    m, h, dm_ds, dh_ds = flow
    J = np.zeros((6, 6))
    J[:3, :3] = Cn + lam_pl * dm_ds
    J[:3, 5] = m
    J[3, :3] = -lam_pl * dh_ds[0]
    J[4, :3] = -lam_pl * dh_ds[1]
    J[3, 3] = 1.0
    J[4, 4] = 1.0
    J[3, 5] = -h[0]
    J[4, 5] = -h[1]
    J[5, :3] = df_ds
    J[5, 3:5] = df_dk
    return J


def _scaled_residual_norm(r, E):
    return float(np.sqrt(np.dot(r[:5], r[:5]) + (r[5] / (E * _TOL2)) ** 2))


def _return_mapping(sigma_trial_pr, ep_t_old, ep_c_old, Cn, p, t, ip):
    """Solve the source's six-equation principal-space plastic corrector."""
    E = p["E"]
    e_trial = Cn @ sigma_trial_pr
    x = np.array([sigma_trial_pr[0], sigma_trial_pr[1], sigma_trial_pr[2],
                  ep_t_old, ep_c_old, 0.0], dtype=float)
    r = _local_residual(x, ep_t_old, ep_c_old, e_trial, Cn, p)
    norm0 = _scaled_residual_norm(r, E)
    if norm0 <= _TOL / _TOL2:
        return x[:3], x[3], x[4], 0

    norm = norm0
    for it in range(1, _MAX_LOCAL_ITER + 1):
        J = _local_jacobian(x, Cn, p)
        try:
            dx = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(J, -r, rcond=1.0e-12)[0]

        if not np.isfinite(dx).all():
            raise RuntimeError(
                f"Concrete return mapping generated a non-finite Newton step at "
                f"t={t:g}, integration point {ip}."
            )

        # Backtracking protects the local update near branch changes and the
        # piecewise tensile/compressive hardening transitions.
        accepted = False
        best = None
        best_norm = np.inf
        step = 1.0
        for _ in range(14):
            candidate = x + step * dx
            candidate[3] = max(candidate[3], ep_t_old)
            candidate[4] = max(candidate[4], ep_c_old)
            candidate[5] = max(candidate[5], 0.0)
            try:
                rc = _local_residual(candidate, ep_t_old, ep_c_old, e_trial, Cn, p)
                nc = _scaled_residual_norm(rc, E)
            except (FloatingPointError, RuntimeError, OverflowError):
                nc = np.inf
            if nc < best_norm:
                best = (candidate, rc)
                best_norm = nc
            if nc < norm * (1.0 - 1.0e-4 * step) or nc <= _TOL / _TOL2:
                x, r, norm = candidate, rc, nc
                accepted = True
                break
            step *= 0.5

        if not accepted:
            if best is not None and best_norm < norm:
                x, r, norm = best[0], best[1], best_norm
            else:
                raise RuntimeError(
                    f"Concrete return mapping stalled at t={t:g}, integration "
                    f"point {ip}, iteration {it}; scaled residual={norm:.3e}."
                )

        if norm <= _TOL / _TOL2:
            if x[3] < ep_t_old - 1.0e-14 or x[4] < ep_c_old - 1.0e-14:
                raise RuntimeError("Concrete plastic history decreased during return mapping.")
            return x[:3], float(x[3]), float(x[4]), it

    raise RuntimeError(
        f"Concrete return mapping did not converge at t={t:g}, integration "
        f"point {ip}; scaled residual={norm:.3e}."
    )


def _polar_log_increment(F_old, F_new):
    """Relative polar rotation and logarithmic stretch increment, batched."""
    F_rel = F_new @ np.linalg.inv(F_old)
    if np.any(np.linalg.det(F_rel) <= 0.0):
        raise RuntimeError("Concrete material update encountered a non-positive relative Jacobian.")
    U_svd, svals, Vh = np.linalg.svd(F_rel)
    R = U_svd @ Vh
    # A positive relative Jacobian must yield a proper polar rotation.
    if np.any(np.linalg.det(R) <= 0.0):
        raise RuntimeError("Could not obtain a proper polar rotation for the concrete update.")
    if np.any(svals <= 0.0):
        raise RuntimeError("Concrete material update encountered a non-positive stretch eigenvalue.")
    logU = np.einsum("nji,nj,njk->nik", Vh, np.log(svals), Vh)
    return R, 0.5 * (logU + np.swapaxes(logU, 1, 2))


def _first_piola(F, sigma):
    J = np.linalg.det(F)
    return J[:, None, None] * (sigma @ np.swapaxes(np.linalg.inv(F), 1, 2))


def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old):
    """Material interface expected by the user's explicit FE driver.

    Parameters follow the same contract as vumat_crystal_plasticity.vumat.
    Stress is returned as global-frame Cauchy stress; energy is per unit
    reference volume and is advanced with trapezoidal P:dF work.
    """
    p = _unpack_props(props)
    F_old = np.asarray(F_old, dtype=float)
    F_new = np.asarray(F_new, dtype=float)
    stress_old = np.asarray(stress_old, dtype=float)
    state_old = np.asarray(state_old, dtype=float)
    energy_old = np.asarray(energy_old, dtype=float)
    n = F_new.shape[0]
    if F_old.shape != (n, 3, 3) or F_new.shape != (n, 3, 3):
        raise ValueError("F_old and F_new must have shape (npoint,3,3).")
    if stress_old.shape != (n, 3, 3) or state_old.shape != (n, NSTATEV):
        raise ValueError("stress_old/state_old have incompatible shapes.")
    if energy_old.shape != (n,):
        raise ValueError("energy_old must have shape (npoint,).")

    E, nu = p["E"], p["nu"]
    G, lame, Cn = _elastic_constants(E, nu)
    I = np.eye(3)
    R, d_eps = _polar_log_increment(F_old, F_new)
    # stress_old is expressed in the old global frame, which is the material
    # corotational frame for this increment. Apply the new rotation only after
    # the constitutive update; rotating stress_old here would cancel rigid-body
    # rotation instead of transporting the Cauchy stress with the body.
    sigma_cor_old = stress_old.copy()

    ep_t_old = state_old[:, 0]
    ep_c_old = state_old[:, 1]
    damage_old = state_old[:, 2]
    if np.any((damage_old < -1.0e-10) | (damage_old >= 1.0)):
        raise RuntimeError("Concrete damage state must satisfy 0 <= damage < 1.")

    sigma_trial = sigma_cor_old / (1.0 - damage_old)[:, None, None]
    tr_de = np.trace(d_eps, axis1=1, axis2=2)
    sigma_trial += 2.0 * G * d_eps + lame * tr_de[:, None, None] * I
    sigma_trial = 0.5 * (sigma_trial + np.swapaxes(sigma_trial, 1, 2))

    sigma_new_cor = np.empty_like(sigma_trial)
    state_new = state_old.copy()

    alpha, gamma, tan_omega = _yield_parameters(p)
    del alpha, gamma  # computed inside the scalar yield evaluator as well

    for ip in range(n):
        vals, Q = np.linalg.eigh(sigma_trial[ip])  # ascending eigenvalues
        order = np.argsort(vals)[::-1]
        sigma_pr_trial = vals[order]
        Q = Q[:, order]

        ep_t = float(ep_t_old[ip])
        ep_c = float(ep_c_old[ip])
        damage = float(damage_old[ip])
        f_trial, _, _, _, _ = _yield_value_and_derivatives(sigma_pr_trial, ep_t, ep_c, p)

        # Same elastic/plastic switch used by the Fortran source:
        # ff/E < 2*tol is treated as elastic.
        if f_trial / E < 2.0 * _TOL:
            sigma_eff_pr = sigma_pr_trial
        else:
            sigma_eff_pr, ep_t, ep_c, _ = _return_mapping(
                sigma_pr_trial, ep_t, ep_c, Cn, p, t, ip
            )
            _, _, _, _, dc, d_t = _strength_damage_law(ep_c, ep_t, p)
            damage = 1.0 - (1.0 - dc) * (1.0 - d_t)
            damage = max(damage, float(damage_old[ip]))
            damage = float(np.clip(damage, 0.0, 1.0 - 1.0e-12))

        sigma_eff_tensor = (Q * sigma_eff_pr[None, :]) @ Q.T
        sigma_new_cor[ip] = (1.0 - damage) * sigma_eff_tensor
        state_new[ip, 0] = ep_t
        state_new[ip, 1] = ep_c
        state_new[ip, 2] = damage

    sigma_new = R @ sigma_new_cor @ np.swapaxes(R, 1, 2)
    sigma_new = 0.5 * (sigma_new + np.swapaxes(sigma_new, 1, 2))

    # Total internal work per reference volume, matching the energy convention
    # in the existing crystal-plasticity material module.
    P_old = _first_piola(F_old, stress_old)
    P_new = _first_piola(F_new, sigma_new)
    energy_new = energy_old + 0.5 * np.sum(
        (P_old + P_new) * (F_new - F_old), axis=(1, 2)
    )

    if not (np.isfinite(sigma_new).all() and np.isfinite(state_new).all()
            and np.isfinite(energy_new).all()):
        raise RuntimeError(f"Non-finite concrete response at t={t:g}.")
    return sigma_new, state_new, energy_new
