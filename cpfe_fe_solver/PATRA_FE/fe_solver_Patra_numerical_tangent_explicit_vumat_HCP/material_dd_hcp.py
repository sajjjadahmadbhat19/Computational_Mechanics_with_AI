"""
HCP DISLOCATION-DENSITY CRYSTAL PLASTICITY WITH TENSILE TWINNING (magnesium) in the
solver's umat contract. The equations and constants are those of
vumat_dd_crystal_plasticity_hcp.py, which is imported unchanged.

umat_dd_hcp   backward Euler in the slip and twin increments of all 24 systems
              (18 slip + 6 twin). Use this one. The explicit vumat needs dt of about
              0.004 s (and sub-stepping) at 1e-3 1/s.

statev (159): same layout as the vumat (hcp.STATE_NAMES); PEEQ is statev149.
              The lattice orientation lives in the state as the 3x3 matrix g.

Same philosophy as material_dd.py (all of it tends to the vumat as dt -> 0):
  * slip and twin increments, Fp, elastic stress, back stress      : implicit
  * slip resistance, back-stress source, twin drag hardening       : start of the increment
  * mobile / immobile densities, twin fractions                    : updated after the solve
    with the new increments (as the vumat). An increment is rejected (MaterialError, so the
    solver cuts dt) when a density changes by more than DRHO_MAX.

Twinning:
  * The variant is locked at the start of the first increment in which the trial resolved
    stress of some variant exceeds tau_twin: the largest one, the lowest index among ties
    (the vumat locks it once the total twin fraction exceeds 1e-10, the same variant).
  * reorient = 1 (lattice rotated by 180 deg about the twin plane normal above f_reorient)
    is done at the start of the increment, as in the vumat.

Unknowns of the local problem, one per system:
  slip : z_a, a monotone re-parametrisation of the effective stress theta = tau - B,
         |theta| = S + s_t z^(1/p) for z > 0 (z = x^p, x the normalised overstress),
         a linear stretch over the elastic range, and the mirror image for reverse slip.
         The rate law gdot = gdot0 exp(-Q <1 - z>^q) is smooth in z, whereas in theta it
         has an infinite slope at the threshold (x^p with p ~ 0.2-0.35), which makes the
         nearly rate independent systems (basal, prismatic) impossible for Newton.
         Beyond x = 1 the sign preserving power of the vumat is kept.
  twin : the resolved shear stress itself (the twin rate law is a plain power law).
Below the activation threshold the vumat returns the constant gdot_floor, a jump in the
rate law at |theta| = S. Here the rate decays smoothly below the threshold (length C_REG
times s_t), which removes the jump and is invisible in the results.
"""
import numpy as np
import vumat_dd_crystal_plasticity_hcp as hcp
from material import MaterialError, I3

DG_MAX = 0.02        # largest slip / twin shear increment per system in one time step
DRHO_MAX = 0.25      # largest relative density change per system in one time step
C_REG = 0.01         # decay length of the rate law below threshold, as a fraction of s_t
STEP_Z = 0.3         # largest Newton change of a slip unknown z
STEP_TWIN = 0.3      # largest Newton change of a twin stress, as a fraction of drag_twin

NS, NT = hcp.NSLIP, hcp.NTWIN
N = NS + NT
IDX = hcp.IDX

# ---------------------------------------------------------------------------
# Magnesium constants of rho-CP Mg_props.in (mm, N, s, MPa, K), one column per family
# ---------------------------------------------------------------------------
_MG_FAMILY = """
name      basal      prism      pyr_a      pyr_ca
b         3.21e-7    3.21e-7    6.12e-7    6.12e-7
gdot0     1.0        1.0e-2     40.0       1.0e-3
c_dF      0.11       0.2        1.43       0.1
p         0.2        0.2        0.3        0.2
q         1.7        1.7        1.5        1.7
tau0      2.0        21.0       50.0       38.0
k_HP      0.0        0.0        0.0        0.0
d_grain   50.0       50.0       50.0       50.0
s_t       5.0        21.0       100.0      5.0
p0        1.0        1.0        1.0        1.0
alpha     0.35       0.535      0.35       0.35
k_trap    0.0015     0.98       0.8        3.4
A_lat     0.2        0.2        0.2        0.2
rho_mob0  1.0e4      1.0e4      1.0e4      1.0e4
rho_imm0  1.0e4      1.0e4      1.0e4      1.0e4
d_disl0   5.0e-5     5.0e-5     5.0e-5     5.0e-5
k_mul     0.0017     1.0        1.0        3.5
R_c       1.9386e-6  1.9386e-6  1.9386e-6  3.6462e-6
k_ann     1.0        1.0        1.0        1.0
k_dyn     0.5        180.0      500.0      350.0
k_bs1     0.0        0.0        0.0        0.0
k_bs2     0.0        0.0        0.0        0.0
"""


def mg_props(psi=0.0, theta=0.0, phi=0.0, **override):
    """Full property dict for magnesium at 300 K. Any entry can be overridden."""
    mg = dict(C11=59400.0, dC11_dT=0.0, C12=25610.0, dC12_dT=0.0, C13=21440.0,
              dC13_dT=0.0, C33=61600.0, dC33_dT=0.0, C44=16400.0, dC44_dT=0.0,
              G=16400.0, dG_dT=0.0, ca=1.624,
              tau_twin=2.0, drag_twin=10.0, gdot0_twin=1.0e-3, n_twin=20.0,
              gamma_twin=0.1289, f_reorient=0.9, twin_hard=1000.0, twin_hard_exp=10.0,
              temp=300.0, k_B=1.3806503e-20, rho_min=1.0e2, gdot_floor=1.0e-18,
              reorient=0.0)
    for row in _MG_FAMILY.split("\n")[2:-1]:
        name, *values = row.split()
        mg.update({"%s_%s" % (name, f): float(v)
                   for f, v in zip(("bas", "pri", "pya", "pyc"), values)})
    mg.update(psi=psi, theta=theta, phi=phi)
    mg.update(override)
    return mg


def hcp_material(props):
    """props: dict with the names in hcp.PROPS_NAMES -> (umat, props, statev0)."""
    arr = np.array([props[k] for k in hcp.PROPS_NAMES], dtype=float)
    p = dict(props, array=arr, c=hcp._constants(arr))
    return (umat_dd_hcp, p, hcp.initial_state(1, arr)[0])


def umat_dd_hcp(F_old, F_new, statev, props, time, dtime):
    with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
        return _implicit(F_new, statev, props, dtime)


def _implicit(F, statev, P, dt):
    c = P["c"]; p = c["p"]; a = c["a"]
    st_ = a["s_t"]; pp = a["p"]; q = a["q"]; Q = c["Q"]; g0 = a["gdot0"]
    gthr = g0*np.exp(-Q); cr = C_REG*st_

    g = statev[IDX["g"]].reshape(3, 3).copy()
    Fp0 = statev[IDX["Fp"]].reshape(3, 3)
    f0 = statev[IDX["ftwin"]].copy()
    variant = int(statev[IDX["variant"]])
    gref = float(statev[IDX["gamma_ref"]])
    gd_prev = statev[IDX["gdot"]].copy()
    n_reor = float(statev[IDX["n_reorient"]])

    # ---- optional twin reorientation (start of the increment, as the vumat) ----
    if p["reorient"] and f0.sum() >= p["f_reorient"]:
        nrm = c["n"][NS + int(np.argmax(f0))]
        g = g @ (2.0*np.outer(nrm, nrm) - I3)
        f0[:] = 0.0; variant = -1; gd_prev[:] = 0.0; n_reor += 1.0

    s = c["s"] @ g.T; m = c["n"] @ g.T                        # (24,3) lab frame
    Pm = s[:, :, None]*m[:, None, :]                          # Schmid tensors
    Psym = 0.5*(Pm + Pm.transpose(0, 2, 1)).reshape(N, 9)
    PFp0 = Pm @ Fp0
    Crot = np.einsum("ia,jb,kc,ld,abcd->ijkl", g, g, g, g, c["C0"], optimize=True).reshape(9, 9)

    rm0 = statev[IDX["rhom"]]; ri0 = statev[IDX["rhoi"]]; rho0 = rm0 + ri0
    B0 = statev[IDX["back"]]
    S = hcp._resistance(rho0[None], c)[0]                     # slip resistance (old rho)
    hB = a["k_bs1"]*a["alpha"]*p["G"]*a["b"]*np.sqrt(rho0)    # back stress source
    k2 = a["k_bs2"]

    def response(dg):
        Fp = Fp0 + np.tensordot(dg, PFp0, 1)
        detFp = np.linalg.det(Fp)
        if not (detFp > 0 and np.isfinite(detFp)):
            return None
        Fp = Fp/np.cbrt(detFp)
        Fpinv = np.linalg.inv(Fp)
        Fe = F @ Fpinv
        E = 0.5*(Fe.T @ Fe - I3)
        Sx = (Crot @ E.ravel()).reshape(3, 3)                 # 2nd PK
        tau = np.sum((s @ Sx)*m, axis=1)
        return Fp, Fpinv, Fe, Sx, tau

    # ---- trial state, twin variant lock, twin drag ------------------------------
    trial = response(np.zeros(N))
    tau_tr = trial[4]
    if variant < 0:
        tw = tau_tr[NS:]
        top = tw.max()
        if top > p["tau_twin"]:
            variant = int(np.argmax(tw >= top - 1e-6*abs(top)))
    allowed = np.ones(NT, bool) if variant < 0 else (np.arange(NT) == variant)
    drag = p["drag_twin"]
    if variant >= 0 and f0.sum() >= p["f_reorient"] and not p["reorient"]:
        Ep = 0.5*(Fp0.T @ Fp0 - I3)
        k = NS + variant
        gbar = s[k] @ Ep @ m[k]
        if gref == 0.0:
            gref = gbar
        ratio = abs(gbar/gref) if gref != 0.0 else 1.0
        drag = max(p["drag_twin"] + p["twin_hard"]*(ratio**p["twin_hard_exp"] - 1.0),
                   p["drag_twin"])

    # ---- slip: z -> theta, rate and their derivatives ---------------------------
    zl = -2.0*S/st_

    def R_of(zeta):
        """Rate magnitude gdot0 exp(-Q sgn(1-z)|1-z|^q) and its derivative."""
        d = 1.0 - zeta
        ad = np.abs(d)
        e = np.minimum(-Q*np.sign(d)*ad**q, 80.0)
        r = g0*np.exp(e)
        return r, r*Q*q*np.maximum(ad, 1e-12)**(q - 1.0)

    def slip_map(z):
        pos = z > 0.0; neg = z < zl
        zp = np.maximum(z, 0.0); zn = np.maximum(zl - z, 0.0)
        Th = np.where(pos, S + st_*zp**(1.0/pp), np.where(neg, -S - st_*zn**(1.0/pp), S + st_*z))
        dTh = np.where(pos, st_/pp*zp**(1.0/pp - 1.0),
                       np.where(neg, st_/pp*zn**(1.0/pp - 1.0), st_))
        Rp, dRp = R_of(zp); Rn, dRn = R_of(zn)
        e1 = np.exp(np.minimum(Th - S, 0.0)/cr)
        e2 = np.exp(np.minimum(-Th - S, 0.0)/cr)
        rate = np.where(pos, Rp, np.where(neg, -Rn, gthr*(e1 - e2)))
        drate = np.where(pos, dRp, np.where(neg, dRn, gthr/cr*(e1 + e2)*st_))
        return Th, dTh, rate, drate

    def evaluate(z):
        Th, dTh, rate, drate = slip_map(z[:NS])
        over = np.maximum(z[NS:] - p["tau_twin"], 0.0)
        gdt = np.where(allowed, p["gdot0_twin"]*(over/drag)**p["n_twin"], 0.0)
        dgdt = np.where(over > 0.0, p["n_twin"]*gdt/np.maximum(over, 1e-300), 0.0)
        dg = dt*np.concatenate([rate, gdt])
        if not np.all(np.isfinite(dg)) or np.max(np.abs(dg)) > 0.5:
            return None
        ddg = dt*np.concatenate([drate, dgdt])
        sgn = np.where(Th >= 0.0, 1.0, -1.0)
        adg = np.abs(dg[:NS])
        B = (B0 + hB*sgn*adg)/(1.0 + k2*adg)                  # backward Euler back stress
        resp = response(dg)
        if resp is None:
            return None
        Fp, Fpinv, Fe, Sx, tau = resp
        r = np.concatenate([Th - (tau[:NS] - B), z[NS:] - tau[NS:]])
        return r, dg, ddg, dTh, sgn, adg, B, Th, Fp, Fpinv, Fe, Sx, tau

    # ---- starting point: previous rates where active, elastic trial otherwise ----
    th0 = np.clip(tau_tr[:NS] - B0, -0.98*S, 0.98*S)
    z0 = (th0 - S)/st_                                        # in the elastic stretch
    gp = gd_prev[:NS]
    shape = -np.log(np.maximum(np.abs(gp), 1e-300)/g0)/Q
    ok = (np.abs(gp) > 1e-20) & (shape < 1.0)
    zeta = 1.0 - np.sign(shape)*np.abs(shape)**(1.0/q)
    zpl = np.where(gp >= 0.0, zeta, -zeta + zl)
    z0 = np.where(ok & (zeta > 0.0), zpl, z0)
    tw0 = np.minimum(tau_tr[NS:], p["tau_twin"])
    gtp = gd_prev[NS:]
    tw0 = np.where((gtp > 1e-20) & allowed,
                   p["tau_twin"] + drag*(gtp/p["gdot0_twin"])**(1.0/p["n_twin"]), tw0)
    z = np.concatenate([z0, tw0])

    cur = evaluate(z)
    tol = 1e-9*max(S.max(), 1.0)
    cap = np.concatenate([np.full(NS, STEP_Z), np.full(NT, STEP_TWIN*drag)])

    for it in range(150):
        if cur is None:
            raise MaterialError("HCP crystal plasticity: invalid plastic deformation")
        r, dg, ddg, dTh, sgn, adg, B, Th, Fp, Fpinv, Fe, Sx, tau = cur
        if np.max(np.abs(r)) < tol:
            break
        # Jacobian dr/dz (the small det(Fp) correction is left out)
        dFe = -Fe @ (PFp0 @ Fpinv)                            # (24,3,3) d Fe / d dg_b
        dE = Fe.T @ dFe
        dE = 0.5*(dE + dE.transpose(0, 2, 1)).reshape(N, 9)
        dtau = Psym @ Crot @ dE.T                             # (24,24) d tau_a / d dg_b
        dB = np.zeros(N)
        dB[:NS] = (hB*sgn - k2*B0)/(1.0 + k2*adg)**2*sgn*ddg[:NS]
        diag = np.concatenate([dTh, np.ones(NT)])
        J = np.diag(diag) - dtau*ddg[None, :] + np.diag(dB)
        dz = np.clip(np.linalg.solve(J, -r), -cap, cap)
        step = 1.0
        for _ in range(40):
            trial_ = evaluate(z + step*dz)
            if trial_ is not None and np.linalg.norm(trial_[0]) < (1 - 1e-4*step)*np.linalg.norm(r):
                break
            step *= 0.5
        else:
            raise MaterialError("HCP crystal plasticity: line search failed")
        z, cur = z + step*dz, trial_
    else:
        raise MaterialError("HCP crystal plasticity: local Newton did not converge")

    if np.max(np.abs(dg)) > DG_MAX:
        raise MaterialError("HCP crystal plasticity: slip increment too large")

    # ---- densities and twin fractions with the new increments (as the vumat) ----
    dgs = np.abs(dg[:NS])
    L = np.sqrt(rho0)
    rm1 = np.maximum(rm0 + dgs*((a["k_mul"] - a["k_trap"])*L - a["k_ann"]*a["R_c"]*rm0)/a["b"],
                     p["rho_min"])
    ri1 = np.maximum(ri0 + dgs*(a["k_trap"]*L/a["b"] - a["k_dyn"]*ri0), p["rho_min"])
    if max(np.max(np.abs(rm1 - rm0)/rm0), np.max(np.abs(ri1 - ri0)/ri0)) > DRHO_MAX:
        raise MaterialError("HCP crystal plasticity: density change too large")
    f1 = f0 + dg[NS:]/p["gamma_twin"]

    sigma = Fe @ Sx @ Fe.T/np.linalg.det(Fe)
    adg_all = np.abs(dg)
    dWp = np.sum(np.abs(tau)*adg_all)
    dev = sigma - np.trace(sigma)/3*I3
    vm = np.sqrt(1.5*np.sum(dev*dev))
    new = statev.copy()
    new[IDX["g"]] = g.ravel()
    new[IDX["Fp"]] = Fp.ravel()
    new[IDX["gdot"]] = dg/dt
    new[IDX["gacc"]] = statev[IDX["gacc"]] + adg_all
    new[IDX["tauc"]] = S
    new[IDX["back"]] = B
    new[IDX["rhom"]] = rm1
    new[IDX["rhoi"]] = ri1
    new[IDX["ftwin"]] = f1
    new[IDX["variant"]] = variant
    new[IDX["gamma_ref"]] = gref
    new[IDX["n_reorient"]] = n_reor
    new[IDX["x_max"]] = np.max(np.maximum(np.abs(Th) - S, 0.0)/st_)
    new[IDX["PEEQ"]] = statev[IDX["PEEQ"]] + (dWp/vm if vm > 1e-16 else dWp)
    new[IDX["Wp"]] = statev[IDX["Wp"]] + dWp
    new[IDX["rhom_total"]] = rm1.sum()
    new[IDX["rhoi_total"]] = ri1.sum()
    new[IDX["ftwin_total"]] = f1.sum()
    for k, name in enumerate(hcp.FAMILIES):
        new[IDX["slip_" + name]] = statev[IDX["slip_" + name]] + dgs[hcp.FAMILY_OF_SLIP == k].sum()
    new[IDX["slip_twin"]] = statev[IDX["slip_twin"]] + adg_all[NS:].sum()
    return sigma, new, None
