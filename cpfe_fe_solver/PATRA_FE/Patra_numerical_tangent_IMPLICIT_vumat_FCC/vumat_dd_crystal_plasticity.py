"""
vumat_dd_crystal_plasticity_implicit.py  -  implicit (Newton-Raphson) integration
of the finite-strain dislocation-density based crystal plasticity model for FCC
single crystals
================================================================================

Python port of the integration algorithm in DDCPStressUpdate.C, cast in the
material contract of the explicit driver. Same interface, same props, same 88
state variables as vumat_dd_crystal_plasticity.py, so in the driver only the
material name changes:

    material="vumat_dd_crystal_plasticity_implicit"

Algorithm (from DDCPStressUpdate.C; 0 = start, 1 = end of the (sub)increment)

  Unknowns: the 12 slip rates gdot_a at the END of the increment.

  NR_residual(gdot)
      A      = dt sum_a gdot_a s_a (x) n_a            (intermediate config.)
      Fp1^-1 = Fp0^-1 . (I + A sin(w)/w + A.A (1-cos w)/w^2)^-1 ,  w = sqrt(|A|^2/2)
      Fe     = F1 Fp1^-1 ,  S = C : (Fe^T Fe - I)/2 ,  sigma = Fe S Fe^T / det Fe
      s_a    = Fe s0_a ,  n_a = n0_a Fe^-1 ,  tau_a = s_a . sigma . n_a
      rho_m1 = rho_m0 + dt |gdot| ( k_mul L_a - k_ann R_c rho_m0 - k_trap L_a ) / b
      rho_i1 = rho_i0 + dt |gdot| ( k_trap L_a / b - k_dyn rho_i0 )
               (L_a = sqrt(sum_b H_ab (rho_m0+rho_i0)_b), both floored at rho_min)
      B1     = B0 + dt |gdot| ( k_bs1 alpha G b sqrt(rho1) sgn(tau - B0) - k_bs2 B0 )
      S_a    = tau0 + k_HP/sqrt(d) + alpha G b sqrt(sum_b A_ab rho1_b)
      gdot*  = gdot0 exp(-dF/(kT) <1-x^p>^q) sgn(tau-B1) , x = (|tau-B1|-S_a)/s_t
               (gdot_floor if |tau-B1| <= S_a)
      r      = gdot - gdot* ,   sse = sqrt( sum |gdot| r^2 / max|gdot| ) / 12

  Newton-Raphson on r(gdot) = 0 with the approximate Jacobian of the C++ code,
  a halving line search on sse, convergence when sse <= TOL. If the sse does not
  drop by at least a factor 2 in a Newton step, the (sub)increment is split in
  two. Sub-increments are coarsened again after they converge.

Mapping of the C++ material constants onto props (same as the explicit module)
    k_rho -> alpha        p0*A_latent -> A_self, A_lat      k_I -> k_trap
    k_M -> k_mul          k_D -> k_dyn        hp_coeff -> k_HP
    frictional_stress -> s_t     enthalpy_const*G*b^3 -> c_dF G b^3
    H (identity in the C++) -> 1 on the diagonal, h_lat elsewhere (0 = C++)

State variables (88): see STATE_NAMES (identical to the explicit module).

Units: any consistent set (mm, N, s, MPa, K in the examples).

The material point loop is plain Python (each point has its own Newton iteration
and its own sub-increment history), so the cost is linear in the number of
integration points.
"""

import numpy as np

MATERIAL_NAME = "Dislocation-density based finite-strain crystal plasticity (FCC, implicit NR)"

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

# ---- solver controls (the C++ parameter "tol" is 1e-6) ------------------------
TOL = 1.0e-6          # converged when sse <= TOL
MAX_LOOPS = 20        # line-search halvings (max_loops in the C++ header)
MAX_NR = 200          # Newton iterations per (sub)increment (C++: 10000)
MAX_SUBINC = 4096     # largest allowed number of sub-increments (C++: 10000)

NSLIP = 12

# ---- state layout (identical to the explicit module) --------------------------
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

# ---- FCC slip systems, same order as the explicit module / Fortran -------------
_NORMALS = np.array([[1, 1, 1]] * 3 + [[1, -1, -1]] * 3
                    + [[-1, -1, 1]] * 3 + [[-1, 1, -1]] * 3, dtype=float)
_DIRS = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0],
                  [0, -1, 1], [-1, 0, -1], [1, 1, 0],
                  [0, -1, -1], [1, 0, 1], [-1, 1, 0],
                  [0, 1, 1], [1, 0, -1], [-1, -1, 0]], dtype=float)
XM_XTAL = _NORMALS / np.linalg.norm(_NORMALS, axis=1, keepdims=True)
XS_XTAL = _DIRS / np.linalg.norm(_DIRS, axis=1, keepdims=True)
assert np.allclose(np.sum(XM_XTAL * XS_XTAL, axis=1), 0.0)

_I3 = np.eye(3)
_ERR = dict(over="ignore", invalid="ignore", divide="ignore")


# ---------------------------------------------------------------------
# helpers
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
    M = np.full((NSLIP, NSLIP), float(off))
    np.fill_diagonal(M, diag)
    return M


def slip_resistance(rho, p):
    """Taylor law with latent interaction. rho = mobile + immobile, (...,12)."""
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
    """Forward Euler on the mobile and immobile densities (explicit-module helper,
    kept because other code imports it; the implicit vumat has its own)."""
    H = slip_matrix(1.0, p["h_lat"])
    L = np.sqrt((rho_m + rho_i) @ H.T)          # inverse mean free path
    b = p["b"]
    drm = (p["k_mul"] * L / b - p["k_ann"] * p["R_c"] * rho_m / b
           - p["k_trap"] * L / b) * np.abs(gd)
    dri = (p["k_trap"] * L / b - p["k_dyn"] * rho_i) * np.abs(gd)
    return (np.maximum(rho_m + drm * dt, p["rho_min"]),
            np.maximum(rho_i + dri * dt, p["rho_min"]))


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


def _sgn(x):
    """C++ sgn(): +1 for x >= 0, -1 otherwise."""
    return np.where(x < 0.0, -1.0, 1.0)


def _power(x, y):
    """C++ power(): sign preserving x^y, evaluated through log10 and capped."""
    x = np.asarray(x, dtype=float)
    zero = x == 0.0
    with np.errstate(**_ERR):
        e = y * np.log10(np.abs(np.where(zero, 1.0, x)))
        mag = np.where(e > 300.0, 1.0e300, 10.0 ** np.minimum(e, 300.0))
    ans = np.where(x < 0.0, -mag, mag)
    if y > 0.0:
        z = 0.0
    elif y < 0.0:
        z = 1.0e300
    else:
        z = 1.0
    return np.where(zero, z, ans)


def _slip_rate(te, s_a, p, barrier):
    """Thermally activated glide rate, gdot_floor below the threshold."""
    over = np.abs(te) - s_a
    with np.errstate(**_ERR):
        x = over / p["s_t"]
        shape = _power(1.0 - _power(x, p["p"]), p["q"])
        rate = p["gdot0"] * np.exp(-barrier * shape) * _sgn(te)
    return np.where(over > 0.0, rate, p["gdot_floor"])


class _Ctx:
    """Everything that stays fixed while one (sub)increment is solved."""


def _kinematics(c, Fel):
    """Fe -> current slip directions / normals, Cauchy stress, resolved shear."""
    det = np.linalg.det(Fel)
    if det == 0.0:
        Fel = _I3.copy()
        det = 1.0
    Fel_inv = np.linalg.inv(Fel)
    xs = c.xs0 @ Fel.T                       # xs_i  = Fe_ij xs0_j
    xm = c.xm0 @ Fel_inv                     # xm_i  = xm0_j Fe^-1_ji
    E = 0.5 * (Fel.T @ Fel - _I3)
    Spk2 = np.einsum("ijkl,kl->ij", c.C, E)
    sig = Fel @ Spk2 @ Fel.T / det
    tau = np.einsum("ai,aj,ij->a", xs, xm, sig)
    return Fel, sig, tau


def _nr_residual(c, gdt):
    """NR_residual of the C++ code. Returns (residual, sse, side), where side
    holds the quantities that belong to this trial slip-rate vector."""
    p, dt = c.p, c.dt
    with np.errstate(**_ERR):
        # plastic part of F from the slip rates
        A = dt * np.einsum("a,ai,aj->ij", gdt, c.xs0, c.xm0)
        omega = np.sqrt(0.5 * np.sum(A * A))
        if omega > 0.0:
            M = (A * np.sin(omega) / omega
                 + (A @ A) * (1.0 - np.cos(omega)) / omega ** 2)
        else:
            M = np.zeros((3, 3))
        M = M + _I3
        Fp_inv = c.Fp_inv0 @ np.linalg.inv(M)

        Fel, sig, tau = _kinematics(c, c.F1 @ Fp_inv)

        # dislocation densities (old densities in the rates, new slip rates)
        rho0 = c.rm0 + c.ri0
        sum1 = c.H @ rho0
        L = np.sqrt(sum1)
        agd = np.abs(gdt)
        b = p["b"]
        drm = (p["k_mul"] * L / b - p["k_ann"] * p["R_c"] * c.rm0 / b
               - p["k_trap"] * L / b) * agd
        dri = (p["k_trap"] * L / b - p["k_dyn"] * c.ri0) * agd
        rm = np.maximum(c.rm0 + drm * dt, p["rho_min"])
        ri = np.maximum(c.ri0 + dri * dt, p["rho_min"])

        # back stress (new densities, old back stress)
        rho = rm + ri
        dB = (p["k_bs1"] * p["alpha"] * p["G"] * b * np.sqrt(rho)
              * _sgn(tau - c.B0) - p["k_bs2"] * c.B0) * agd
        B = c.B0 + dB * dt

        # slip resistance and new slip rate
        s_a = slip_resistance(rho, p)
        te = tau - B
        shr = _slip_rate(te, s_a, p, c.barrier)

        r = np.clip(gdt - shr, -1.0e100, 1.0e100)

        sse = np.sum(agd * r * r)
        gmax = np.max(agd)
        if gmax > 1.0e-18:
            sse = np.sqrt(sse / gmax) / NSLIP

    side = dict(Fp_inv=Fp_inv, Fel=Fel, sig=sig, tau=tau, rm=rm, ri=ri, B=B,
                s_a=s_a)
    return r, sse, side


def _initial_rates(c):
    """First estimate of gdot: the flow rule at the start of the increment."""
    Fel, sig, tau = _kinematics(c, c.F0 @ c.Fp_inv0)[0:3]
    s_a = slip_resistance(c.rm0 + c.ri0, c.p)
    return _slip_rate(tau - c.B0, s_a, c.p, c.barrier)


def _jacobian(c, gd, r, side):
    """array3 = d(residual)/d(gdot), as in the C++ code."""
    p, dt, b = c.p, c.dt, c.p["b"]
    n = NSLIP
    agd = np.abs(gd)
    sg = _sgn(gd)
    rm, ri, tau, B, s_a = side["rm"], side["ri"], side["tau"], side["B"], side["s_a"]
    rho = rm + ri
    sum1 = c.H @ rho

    # mobile density: drho_m/dgdot (diagonal)
    dl = -0.5 * c.d_disl ** 2 / np.sqrt(sum1)
    temp2 = (p["k_mul"] / b / c.d_disl - p["k_trap"] / b / c.d_disl
             - p["k_ann"] * p["R_c"] * rm / b) * (sg * dt)
    temp1 = (1.0 + (p["k_mul"] / b / c.d_disl ** 2) * dl * agd * dt
             + p["k_ann"] * p["R_c"] * agd * dt / b
             + 0.5 * p["k_trap"] * agd * dt / np.sqrt(sum1) / b)
    drhom = np.diag(temp2 / temp1)

    # immobile density
    t3 = p["k_trap"] * np.sqrt(sum1) / b - p["k_dyn"] * ri
    t4 = (1.0 - dt * agd * 0.5 * p["k_trap"] / b / np.sqrt(sum1)
          + p["k_dyn"] * dt * agd)
    drhoi = np.diag(t3 * sg * dt / t4)

    drho = drhom + drhoi

    # back stress
    sgt = _sgn(tau - B)
    dbs = ((p["k_bs1"] * 0.5 * p["alpha"] * p["G"] * b / np.sqrt(rho)
            * dt * sgt * agd)[:, None] * drho)
    dbs = dbs + np.diag(p["k_bs1"] * p["alpha"] * p["G"] * b * dt * np.sqrt(rho) * sgt * sg
                        - p["k_bs2"] * dt * B * sg)
    dbs = dbs / (1.0 + p["k_bs2"] * agd * dt)[:, None]

    # athermal slip resistance (the s_t derivative is zero)
    Amat = c.Amat
    sumA = Amat @ rho
    dsa = 0.5 * p["alpha"] * p["G"] * b * Amat * drho / np.sqrt(sumA)[:, None]

    # flow-rule derivative
    te = tau - B
    x = (np.abs(te) - s_a) / p["s_t"]
    sgte = _sgn(te)
    coef = (p["p"] * p["q"] * c.barrier
            * _power(1.0 - _power(x, p["p"]), p["q"] - 1.0)
            * _power(x, p["p"] - 1.0))
    term = ((c.dTaudGd - dbs) * sgte[:, None] - dsa) / p["s_t"]
    return -(gd * coef)[:, None] * term + np.eye(n)


# ---------------------------------------------------------------------
# one (sub)increment: Newton-Raphson on the 12 slip rates
# ---------------------------------------------------------------------
def _solve_increment(c):
    """Returns (status, gd, side). status: 'ok', 'refine' (convergence too
    slow, split the increment) or 'fail'."""
    gd = _initial_rates(c)
    status = "fail"
    for _ in range(MAX_NR):
        r, sse, side = _nr_residual(c, gd)
        sse_ref = sse
        if not np.isfinite(sse):
            return "refine", gd, side

        array3 = _jacobian(c, gd, r, side)
        if not np.all(np.isfinite(array3)):
            return "refine", gd, side
        gradient = 2.0 * (r @ array3)
        try:
            dgd = -np.linalg.solve(array3, r)
        except np.linalg.LinAlgError:
            return "refine", gd, side

        # direction check of the C++ code
        if -np.dot(gradient, dgd) > 0.0:
            dgd = -dgd

        # line search: halve the step until the sse stops improving
        dgd = dgd * 2.0
        improved = False
        n_ctr = 0
        sse_old = sse
        while True:
            sse_old = sse
            dgd = dgd / 2.0
            _, sse, _ = _nr_residual(c, gd + dgd)
            if sse_old <= sse_ref and sse >= sse_old and n_ctr > 0:
                improved = True
                break
            n_ctr += 1
            if n_ctr >= MAX_LOOPS:
                break

        gd = gd + dgd * 2.0
        converged = sse_old <= TOL
        if converged:
            r, sse, side = _nr_residual(c, gd)     # state consistent with final gd
            return "ok", gd, side
        if sse_old > sse_ref / 2.0:
            return "refine", gd, side
    return "fail", gd, None


# ---------------------------------------------------------------------
# one integration point over the full time step
# ---------------------------------------------------------------------
def _integrate_point(p, state, F_old, F_new, dt):
    g = direction_cosines(state[None, I_PSI])[0]
    xs0 = XS_XTAL @ g.T            # slip directions, lab frame, initial orientation
    xm0 = XM_XTAL @ g.T
    C0 = elastic_tensor(p["C11"], p["C12"], p["C44"])
    C = np.einsum("ip,jq,kr,ls,pqrs->ijkl", g, g, g, g, C0)

    Amat = slip_matrix(p["A_self"], p["A_lat"])
    H = slip_matrix(1.0, p["h_lat"])
    # d(tau)/d(gdot) of the C++ code, with the stiffness in the lab frame
    P = np.einsum("ai,aj->aij", xs0, xm0)
    dTaudGd_unit = -np.einsum("aij,ijkl,bkl->ab", P, C, P)

    barrier = p["c_dF"] * p["G"] * p["b"] ** 3 / (p["k_B"] * p["temp"])

    Fp_inv0 = np.linalg.inv(state[I_FP].reshape(3, 3))
    rm0 = state[I_RHOM].copy()
    ri0 = state[I_RHOI].copy()
    B0 = state[I_BACK].copy()
    gacc = state[I_GACC].copy()
    peeq = state[I_PEEQ]
    Wp = state[I_WP]

    dF = F_new - F_old
    N_incr, N_total = 1, 1
    last = None

    while True:
        c = _Ctx()
        c.p, c.barrier, c.Amat, c.H, c.C = p, barrier, Amat, H, C
        c.xs0, c.xm0 = xs0, xm0
        c.dt = dt / N_total
        c.F0 = F_old + dF * (N_incr - 1) / N_total
        c.F1 = F_old + dF * N_incr / N_total
        c.Fp_inv0, c.rm0, c.ri0, c.B0 = Fp_inv0, rm0, ri0, B0
        c.d_disl = 1.0 / np.sqrt(H @ (rm0 + ri0))
        c.dTaudGd = dTaudGd_unit * c.dt

        status, gd, side = _solve_increment(c)

        if status != "ok":
            # restart this sub-increment as the first half of two
            N_incr = 2 * N_incr - 1
            N_total = 2 * N_total
            if N_total > MAX_SUBINC:
                raise RuntimeError("Implicit crystal plasticity: no convergence "
                                   "after %d sub-increments" % (N_total // 2))
            continue

        # converged: commit this sub-increment
        sig, tau = side["sig"], side["tau"]
        dWp = np.sum(np.abs(tau * gd * c.dt))
        dev = sig - np.trace(sig) / 3.0 * _I3
        vm = np.sqrt(1.5 * np.sum(dev * dev))
        peeq += dWp / vm if vm > 1.0e-16 else dWp
        Wp += dWp
        gacc = gacc + np.abs(gd) * c.dt
        Fp_inv0, rm0, ri0, B0 = side["Fp_inv"], side["rm"], side["ri"], side["B"]
        last = (gd, side)

        if N_incr == N_total:
            break
        if N_incr % 2 == 0:            # next sub-increment can be twice as long
            N_incr = N_incr // 2 + 1
            N_total = N_total // 2
        else:
            N_incr += 1

    gd, side = last
    new = np.empty(NSTATEV)
    new[I_PSI] = state[I_PSI]
    new[I_FP] = np.linalg.inv(Fp_inv0).ravel()
    new[I_GDOT] = gd
    new[I_GACC] = gacc
    new[I_TAUC] = side["s_a"]
    new[I_BACK] = B0
    new[I_RHOM] = rm0
    new[I_RHOI] = ri0
    new[I_PEEQ] = peeq
    new[I_WP] = Wp
    new[I_RHOM_TOT] = rm0.sum()
    new[I_RHOI_TOT] = ri0.sum()
    return side["sig"], new


def _first_piola(F, sig):
    return np.linalg.det(F) * sig @ np.linalg.inv(F).T


# ---------------------------------------------------------------------
# the material routine (same contract as the explicit module)
# ---------------------------------------------------------------------
def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old):
    p = dict(zip(PROPS_NAMES, props))
    n = F_new.shape[0]
    sigma = np.empty((n, 3, 3))
    state_new = np.empty_like(state_old)
    energy_new = np.empty(n)

    for i in range(n):
        try:
            sigma[i], state_new[i] = _integrate_point(
                p, state_old[i], F_old[i], F_new[i], dt)
        except RuntimeError as e:
            raise RuntimeError("%s (t=%g, point %d)" % (e, t, i))
        if not (np.all(np.isfinite(sigma[i])) and np.all(np.isfinite(state_new[i]))):
            raise RuntimeError("Non-finite stress/state at t=%g (point %d)" % (t, i))
        P_old = _first_piola(F_old[i], stress_old[i])
        P_new = _first_piola(F_new[i], sigma[i])
        energy_new[i] = energy_old[i] + 0.5 * np.sum((P_old + P_new) * (F_new[i] - F_old[i]))

    return sigma, state_new, energy_new
