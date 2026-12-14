"""
vumat_dd_crystal_plasticity_hcp.py  -  finite-strain, dislocation-density (DD)
based crystal plasticity with tensile twinning for HCP single crystals (explicit)
================================================================================

Explicit version of rho-CP DDCPHCPStressUpdate.C (github.com/apatra6/rhocp),
in the same material contract as the FCC and BCC files. Constants: Mg_props.in.

Deformation systems (24), order of Mg_slip_sys.in
    0-2    basal <a>          {0001}<11-20>      family "bas"
    3-5    prismatic <a>      {10-10}<11-20>     family "pri"
    6-11   pyramidal <a>      {10-11}<11-20>     family "pya"
    12-17  pyramidal <c+a>    {11-22}<11-23>     family "pyc"
    18-23  tensile twin       {10-12}<-1011>     pseudo-slip, polar

Crystal frame: x = a1, z = c.

One sub-step (0 = previous, 1 = this)
    Fp1   = (I + h sum_a gd0_a s_a (x) n_a) / det^(1/3) . Fp0     (slip AND twin)
    Fe    = F Fp1^-1 ,  S = C : (Fe^T Fe - I)/2 ,  sigma = Fe S Fe^T / det Fe
    tau_a = s_a . S . n_a
  slip (18 systems), constants of the family of system a
    B1    = B0 + h |gd0| ( k_bs1 alpha G b sqrt(rho) sgn(tau - B0) - k_bs2 B0 )
    S_a   = tau0 + k_HP/sqrt(d) + alpha G b sqrt( sum_b p0 A_ab rho_b )
    gd1   = gdot0 exp( -c_dF G b^3/(kB T) <1 - x^p>^q ) sgn(tau - B1),
            x = (|tau - B1| - S_a)/s_t > 0 ;  otherwise gdot_floor
    rho_m, rho_i : as FCC/BCC, L_a = sqrt(rho_a)
  twins (6 systems)
    gd1   = gdot0_twin ((tau - tau_twin)/drag)^n_twin  for tau > tau_twin, else 0
    f1    = f0 + h gd1 / gamma_twin
    one variant only (largest tau) once the total twin fraction reaches 1e-10
    reorient = 0 : above f_reorient the drag grows,
                   drag = drag0 + twin_hard ((g/g_ref)^twin_hard_exp - 1),
                   g = sym(s (x) n) : Ep of the selected variant
    reorient = 1 : above f_reorient the lattice of the point is rotated by
                   180 deg about the twin plane normal; fractions are reset

  <.>^q is sign preserving, as in the C++. x > 1 is NOT an error here: with the
  Mg constants <c+a> slip can reach it at high rates. It is reported (SDV x_max).

Sub-stepping
    The forward Euler update is only stable if h < 2/lambda, where
    lambda = sum_a (s_a x n_a):C:(s_a x n_a) d|gd_a|/dtau_a. Basal slip and twinning
    make lambda large, so each increment is split with h <= 1/lambda (F linear).

Differences from DDCPHCPStressUpdate.C
  * explicit update instead of Newton-Raphson
  * tau = s . S . n on the intermediate configuration (C++: current config.)
  * C is rotated by the initial (lattice) orientation (C++: by Fe.R)
  * reorientation: g_new = g . R  (C++: R^T . g, equal only if g = I)
  * equal twin variants: the lowest index is taken, so all points agree
  * twin drag is never below drag0
  * no consistent tangent

Units: mm, N, s, MPa, K.   Props: 109 numbers in the order of Mg_props.in,
then psi, theta, phi [deg], temp, k_B, rho_min, gdot_floor, reorient.
"""

import numpy as np

MATERIAL_NAME = "Dislocation-density based crystal plasticity with twinning (HCP, explicit)"

FAMILIES = ("bas", "pri", "pya", "pyc")
FAMILY_SIZE = (3, 3, 6, 6)
_ELASTIC = ("C11", "dC11_dT", "C12", "dC12_dT", "C13", "dC13_dT", "C33", "dC33_dT",
            "C44", "dC44_dT", "G", "dG_dT", "ca")
FAMILY_PROPS = ("b", "gdot0", "c_dF", "p", "q", "tau0", "k_HP", "d_grain", "s_t",
                "p0", "alpha", "k_trap", "A_lat", "rho_mob0", "rho_imm0",
                "d_disl0",                               # read by rho-CP, unused
                "k_mul", "R_c", "k_ann", "k_dyn", "k_bs1", "k_bs2")
_TWIN = ("tau_twin", "drag_twin", "gdot0_twin", "n_twin", "gamma_twin",
         "f_reorient", "twin_hard", "twin_hard_exp")
_EXTRA = ("psi", "theta", "phi", "temp", "k_B", "rho_min", "gdot_floor", "reorient")
PROPS_NAMES = (_ELASTIC + tuple("%s_%s" % (n, f) for f in FAMILIES for n in FAMILY_PROPS)
               + _TWIN + _EXTRA)

NSLIP, NTWIN = 18, 6
NSYS = NSLIP + NTWIN
FAMILY_OF_SLIP = np.repeat(np.arange(4), FAMILY_SIZE)

# ---- state layout ----------------------------------------------------
_LAYOUT = (("g", 9), ("Fp", 9), ("gdot", NSYS), ("gacc", NSYS), ("tauc", NSLIP),
           ("back", NSLIP), ("rhom", NSLIP), ("rhoi", NSLIP), ("ftwin", NTWIN),
           ("variant", 1), ("gamma_ref", 1), ("n_reorient", 1), ("stiffness", 1),
           ("x_max", 1), ("PEEQ", 1), ("Wp", 1), ("rhom_total", 1),
           ("rhoi_total", 1), ("ftwin_total", 1), ("slip_bas", 1), ("slip_pri", 1),
           ("slip_pya", 1), ("slip_pyc", 1), ("slip_twin", 1))
IDX, STATE_NAMES, _k = {}, [], 0
for _name, _n in _LAYOUT:
    IDX[_name] = slice(_k, _k + _n) if _n > 1 else _k
    STATE_NAMES += [_name] if _n == 1 else ["%s_%d" % (_name, i + 1) for i in range(_n)]
    _k += _n
STATE_NAMES = tuple(STATE_NAMES)
NSTATEV = _k

STATE_OUTPUT = ("PEEQ", "Wp", "rhom_total", "rhoi_total", "ftwin_total", "variant",
                "x_max", "slip_bas", "slip_pri", "slip_pya", "slip_pyc", "slip_twin")

# ---- slip/twin systems: (hkil) normal, [uvtw] direction (Mg_slip_sys.in)
_HKIL = """
 0  0  0  1    1  1 -2  0 |  0  0  0  1   -2  1  1  0 |  0  0  0  1    1 -2  1  0
 1  0 -1  0    1 -2  1  0 |  0  1 -1  0    2 -1 -1  0 | -1  1  0  0    1  1 -2  0
 1  0 -1  1    1 -2  1  0 |  0  1 -1  1   -2  1  1  0 | -1  1  0  1   -1 -1  2  0
-1  0  1  1   -1  2 -1  0 |  0 -1  1  1    2 -1 -1  0 |  1 -1  0  1    1  1 -2  0
 1  1 -2  2   -1 -1  2  3 | -1  2 -1  2    1 -2  1  3 | -2  1  1  2    2 -1 -1  3
-1 -1  2  2    1  1 -2  3 |  1 -2  1  2   -1  2 -1  3 |  2 -1 -1  2   -2  1  1  3
 1  0 -1  2   -1  0  1  1 | -1  0  1  2    1  0 -1  1 |  1 -1  0  2   -1  1  0  1
-1  1  0  2    1 -1  0  1 |  0  1 -1  2    0 -1  1  1 |  0 -1  1  2    0  1 -1  1
"""
_TAB = np.array(_HKIL.replace("|", " ").split(), dtype=float).reshape(NSYS, 8)


def slip_vectors(ca):
    """Unit slip directions and plane normals in the crystal frame, (24,3) each."""
    h, k, l = _TAB[:, 0], _TAB[:, 1], _TAB[:, 3]
    u, v, w = _TAB[:, 4], _TAB[:, 5], _TAB[:, 7]
    n = np.stack([h, (h + 2.0 * k) / np.sqrt(3.0), l / ca], axis=1)
    s = np.stack([1.5 * u, np.sqrt(3.0) * (0.5 * u + v), w * ca], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    assert np.allclose(np.sum(n * s, axis=1), 0.0)
    return s, n


def direction_cosines(psi):
    """psi: (3,) [rad] -> g (3,3), lab = g . crystal (same convention as C++)."""
    s1, s2, s3 = np.sin(psi)
    c1, c2, c3 = np.cos(psi)
    return np.array([[c1 * c3 - s1 * s3 * c2, s1 * c3 + c1 * s3 * c2, s3 * s2],
                     [-c1 * s3 - s1 * c3 * c2, -s1 * s3 + c1 * c3 * c2, c3 * s2],
                     [s1 * s2, -c1 * s2, c2]])


def elastic_tensor(C11, C12, C13, C33, C44):
    """Transversely isotropic stiffness, c axis = crystal z."""
    V = np.zeros((6, 6))
    V[:3, :3] = [[C11, C12, C13], [C12, C11, C13], [C13, C13, C33]]
    V[3, 3] = V[4, 4] = C44
    V[5, 5] = 0.5 * (C11 - C12)
    iv = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
    return V[iv[:, :, None, None], iv[None, None, :, :]]


def _constants(props):
    p = dict(zip(PROPS_NAMES, props))
    for n in ("C11", "C12", "C13", "C33", "C44", "G"):
        p[n] -= p["d%s_dT" % n] * p["temp"]
    # per slip system arrays (18,)
    a = {n: np.array([p["%s_%s" % (n, f)] for f in FAMILIES])[FAMILY_OF_SLIP]
         for n in FAMILY_PROPS}
    A = np.repeat(a["A_lat"][:, None], NSLIP, axis=1)
    np.fill_diagonal(A, 1.0)
    s, n = slip_vectors(p["ca"])
    C0 = elastic_tensor(p["C11"], p["C12"], p["C13"], p["C33"], p["C44"])
    P = np.einsum("ai,aj->aij", s, n)
    return dict(p=p, a=a, s=s, n=n, C0=C0, A=A * a["p0"][None, :],
                M=np.einsum("aij,ijkl,akl->a", P, C0, 0.5 * (P + np.swapaxes(P, 1, 2))),
                Q=a["c_dF"] * p["G"] * a["b"] ** 3 / (p["k_B"] * p["temp"]))


def _resistance(rho, c):
    a, p = c["a"], c["p"]
    return (a["tau0"] + a["k_HP"] / np.sqrt(a["d_grain"])
            + a["alpha"] * p["G"] * a["b"] * np.sqrt(rho @ c["A"].T))


def initial_state(nblock, props):
    c = _constants(props)
    p, a = c["p"], c["a"]
    st = np.zeros((nblock, NSTATEV))
    st[:, IDX["g"]] = direction_cosines(np.radians([p["psi"], p["theta"], p["phi"]])).ravel()
    st[:, IDX["Fp"]] = np.eye(3).ravel()
    st[:, IDX["rhom"]] = a["rho_mob0"]
    st[:, IDX["rhoi"]] = a["rho_imm0"]
    st[:, IDX["tauc"]] = _resistance(st[:, IDX["rhom"]] + st[:, IDX["rhoi"]], c)
    st[:, IDX["variant"]] = -1.0
    st[:, IDX["rhom_total"]] = a["rho_mob0"].sum()
    st[:, IDX["rhoi_total"]] = a["rho_imm0"].sum()
    return st


def _substep(F, h, st, c, t):
    """Advance the state array st (in place) to deformation F over time h."""
    p, a = c["p"], c["a"]
    n = F.shape[0]
    I = np.eye(3)
    g = st[:, IDX["g"]].reshape(n, 3, 3)
    Fp0 = st[:, IDX["Fp"]].reshape(n, 3, 3)
    gd0 = st[:, IDX["gdot"]].copy()
    f0 = st[:, IDX["ftwin"]].copy()
    variant = st[:, IDX["variant"]].astype(int)

    # ---- optional twin reorientation (from the start-of-step fractions) --
    if p["reorient"]:
        hit = np.flatnonzero(f0.sum(axis=1) >= p["f_reorient"])
        for i in hit:
            nrm = c["n"][NSLIP + int(np.argmax(f0[i]))]
            g[i] = g[i] @ (2.0 * np.outer(nrm, nrm) - I)
        f0[hit] = 0.0
        variant[hit] = -1
        gd0[hit] = 0.0              # rates belong to the old lattice
        st[hit, IDX["n_reorient"]] += 1.0

    s0 = np.einsum("cij,mj->cmi", g, c["s"])
    m0 = np.einsum("cij,mj->cmi", g, c["n"])

    # ---- Fp with the previous rates, elastic response ------------------
    dFp = I + h * np.einsum("cm,cmi,cmj->cij", gd0, s0, m0)
    dFp /= (np.linalg.det(dFp) ** (1.0 / 3.0))[:, None, None]
    Fp1 = dFp @ Fp0
    Fe = F @ np.linalg.inv(Fp1)
    E = 0.5 * (np.swapaxes(Fe, 1, 2) @ Fe - I)
    Sc = np.einsum("ijkl,ckl->cij", c["C0"], np.swapaxes(g, 1, 2) @ E @ g)
    S = g @ Sc @ np.swapaxes(g, 1, 2)
    sigma = Fe @ S @ np.swapaxes(Fe, 1, 2) / np.linalg.det(Fe)[:, None, None]
    tau = np.einsum("cmj,cji,cmi->cm", s0, S, m0)
    ts, tw = tau[:, :NSLIP], tau[:, NSLIP:]

    # ---- slip ----------------------------------------------------------
    rm0, ri0 = st[:, IDX["rhom"]], st[:, IDX["rhoi"]]
    rho0 = rm0 + ri0
    B0 = st[:, IDX["back"]]
    agb = a["alpha"] * p["G"] * a["b"]
    sgnB = np.where(ts - B0 >= 0.0, 1.0, -1.0)
    B1 = B0 + h * np.abs(gd0[:, :NSLIP]) * (a["k_bs1"] * agb * np.sqrt(rho0) * sgnB
                                            - a["k_bs2"] * B0)
    Sa = _resistance(rho0, c)
    te = ts - B1
    x = np.maximum(np.abs(te) - Sa, 0.0) / a["s_t"]
    on = x > 0.0
    inner = 1.0 - x ** a["p"]
    shape = np.sign(inner) * np.abs(inner) ** a["q"]
    gds = np.where(on, a["gdot0"] * np.exp(-c["Q"] * shape) * np.where(te >= 0.0, 1.0, -1.0),
                   p["gdot_floor"])

    # ---- twinning --------------------------------------------------------
    ftot = f0.sum(axis=1)
    pick = (variant < 0) & (ftot >= 1.0e-10)
    if pick.any():
        top = np.max(tw, axis=1)
        first = np.argmax(tw >= (top - 1.0e-6 * np.abs(top))[:, None], axis=1)
        variant = np.where(pick & (top > 0.0), first, variant)

    drag = np.full(n, p["drag_twin"])
    Fp_now = Fp0
    Ep = 0.5 * (np.swapaxes(Fp_now, 1, 2) @ Fp_now - I)
    gref = st[:, IDX["gamma_ref"]].copy()
    if not p["reorient"]:
        hard = np.flatnonzero((variant >= 0) & (ftot >= p["f_reorient"]))
        if hard.size:
            k = NSLIP + variant[hard]
            gbar = np.einsum("ci,cij,cj->c", s0[hard, k], Ep[hard], m0[hard, k])
            gref[hard] = np.where(gref[hard] == 0.0, gbar, gref[hard])
            ratio = np.abs(gbar / gref[hard])
            drag[hard] = np.maximum(p["drag_twin"] + p["twin_hard"]
                                    * (ratio ** p["twin_hard_exp"] - 1.0), p["drag_twin"])

    over = np.maximum(tw - p["tau_twin"], 0.0)
    allowed = (variant[:, None] < 0) | (np.arange(NTWIN)[None, :] == variant[:, None])
    gdt = np.where(allowed, p["gdot0_twin"] * (over / drag[:, None]) ** p["n_twin"], 0.0)
    gd1 = np.concatenate([gds, gdt], axis=1)

    # ---- densities and twin fractions with the new rates ----------------
    L = np.sqrt(rho0)
    ag = np.abs(gds)
    rm1 = np.maximum(rm0 + h * ag * ((a["k_mul"] - a["k_trap"]) * L
                                     - a["k_ann"] * a["R_c"] * rm0) / a["b"], p["rho_min"])
    ri1 = np.maximum(ri0 + h * ag * (a["k_trap"] * L / a["b"] - a["k_dyn"] * ri0), p["rho_min"])
    f1 = f0 + h * gdt / p["gamma_twin"]

    if not (np.isfinite(gd1).all() and np.isfinite(sigma).all()):
        raise RuntimeError("Non-finite slip rate/stress at t=%g" % t)

    # ---- stiffness of the flow rules, sets the next sub-step -------------
    xs = np.where(on, x, 1.0)
    D = np.zeros_like(gd1)
    D[:, :NSLIP] = np.where(on & (ag > 1.0e-7),
                            ag * c["Q"] * a["q"] * np.abs(1.0 - xs ** a["p"]) ** (a["q"] - 1.0)
                            * a["p"] * xs ** (a["p"] - 1.0) / a["s_t"], 0.0)
    D[:, NSLIP:] = np.where(gdt > 1.0e-7, p["n_twin"] * gdt / np.maximum(over, 1.0e-9), 0.0)

    # ---- bookkeeping ----------------------------------------------------
    dslip = np.abs(gd1) * h
    dWp = np.sum(np.abs(tau) * dslip, axis=1)
    dev = sigma - (np.trace(sigma, axis1=1, axis2=2) / 3.0)[:, None, None] * I
    vm = np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2)))
    st[:, IDX["PEEQ"]] += np.where(vm > 1.0e-16, dWp / np.maximum(vm, 1.0e-16), dWp)
    st[:, IDX["Wp"]] += dWp
    st[:, IDX["g"]] = g.reshape(n, 9)
    st[:, IDX["Fp"]] = Fp1.reshape(n, 9)
    st[:, IDX["gdot"]] = gd1
    st[:, IDX["gacc"]] += dslip
    st[:, IDX["tauc"]] = Sa
    st[:, IDX["back"]] = B1
    st[:, IDX["rhom"]] = rm1
    st[:, IDX["rhoi"]] = ri1
    st[:, IDX["ftwin"]] = f1
    st[:, IDX["variant"]] = variant
    st[:, IDX["gamma_ref"]] = gref
    st[:, IDX["stiffness"]] = D @ c["M"]
    st[:, IDX["x_max"]] = x.max(axis=1)
    st[:, IDX["rhom_total"]] = rm1.sum(axis=1)
    st[:, IDX["rhoi_total"]] = ri1.sum(axis=1)
    st[:, IDX["ftwin_total"]] = f1.sum(axis=1)
    for k, name in enumerate(FAMILIES):
        st[:, IDX["slip_" + name]] += dslip[:, :NSLIP][:, FAMILY_OF_SLIP == k].sum(axis=1)
    st[:, IDX["slip_twin"]] += dslip[:, NSLIP:].sum(axis=1)
    return sigma


MAX_SUBSTEPS = 2000          # smallest sub-step = dt / MAX_SUBSTEPS
STABILITY = 1.0              # h * lambda limit (forward Euler: < 2)


def vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old):
    c = _constants(props)
    state = state_old.copy()
    done = 0.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        while done < 1.0:
            lam = state[:, IDX["stiffness"]].max()
            frac = 1.0 - done
            if lam * dt * frac > STABILITY:
                frac = max(STABILITY / (lam * dt), 1.0 / MAX_SUBSTEPS)
                frac = min(frac, 1.0 - done)
            done = 1.0 if done + frac > 1.0 - 1.0e-12 else done + frac
            F = F_old + done * (F_new - F_old)
            sigma = _substep(F, frac * dt, state, c, t - dt * (1.0 - done))

    def first_piola(F, sig):
        return np.linalg.det(F)[:, None, None] * (
            sig @ np.swapaxes(np.linalg.inv(F), 1, 2))

    energy_new = energy_old + 0.5 * np.sum(
        (first_piola(F_old, stress_old) + first_piola(F_new, sigma)) * (F_new - F_old),
        axis=(1, 2))
    return sigma, state, energy_new
