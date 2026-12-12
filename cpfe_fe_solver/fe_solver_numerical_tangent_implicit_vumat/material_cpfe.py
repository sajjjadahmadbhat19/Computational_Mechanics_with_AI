"""
CRYSTAL PLASTICITY in the solver's umat contract. The equations and constants are
those of vumat_crystal_plasticity.py, which is imported unchanged.

umat_cpfe           backward Euler in the slip rates. Use this one.
umat_cpfe_explicit  your update as it is (slip rates of the previous step).
                    Stable only for very small dtime (about 0.005 s at 1e-3 1/s).

statev (50): Euler angles 0:3, Fp 3:12, gdot 12:24, gacc 24:36, tauc 36:48,
             PEEQ 48, Wp 49
"""
import numpy as np
import vumat_crystal_plasticity as cp
from material import MaterialError, I3

DG_MAX = 0.02           # largest slip increment per system in one time step

def cpfe_material(props):
    """props: dict with the names in cp.PROPS_NAMES -> (umat, props, statev0)."""
    arr = np.array([props[k] for k in cp.PROPS_NAMES], dtype=float)
    p = dict(props, array=arr,
             C0=cp.elastic_tensor(props["C11"], props["C12"], props["C44"]),
             A=cp.hardening_matrix(props["A00"], props["A01"]))
    return (umat_cpfe, p, cp.initial_state(1, arr)[0])


def umat_cpfe_explicit(F_old, F_new, statev, props, time, dtime):
    try:
        with np.errstate(under="ignore"):        # (tau/tauc)^83 underflows harmlessly
            sig, state_new, _ = cp.vumat(time + dtime, dtime, props["array"],
                                         F_old[None], F_new[None], np.zeros((1, 3, 3)),
                                         statev[None], np.zeros(1))
    except RuntimeError as err:
        raise MaterialError(str(err))
    return sig[0], state_new[0], None


def umat_cpfe(F_old, F_new, statev, props, time, dtime):
    """Unknowns y_a = sgn(dg_a) |dg_a/(g0 dt)|^m for the 12 slip increments dg_a,
    so the flow rule reads  y_a tauc_a = tau_a  and stays well scaled although
    the rate exponent 1/m is about 83."""
    with np.errstate(under="ignore"):
        return _implicit(F_new, statev, props, dtime)


def _implicit(F, statev, p, dt):
    n = 1.0/p["am"]; d0 = p["g0"]*dt
    C0, A, h0, ss, ah = p["C0"], p["A"], p["h0"], p["s_sat"], p["ah"]
    g = cp.direction_cosines(statev[None, cp.I_PSI])[0]
    s = cp.XS_XTAL @ g.T; m = cp.XM_XTAL @ g.T              # (12,3) lab frame
    P = s[:, :, None]*m[:, None, :]                          # Schmid tensors
    Psym = 0.5*(P + P.transpose(0, 2, 1)).reshape(12, 9)
    Fp0 = statev[cp.I_FP].reshape(3, 3); tc0 = statev[cp.I_TAUC]
    PFp0 = P @ Fp0
    Crot = np.einsum("ia,jb,kc,ld,abcd->ijkl", g, g, g, g, C0, optimize=True).reshape(9, 9)

    def evaluate(y):
        """Residual, merit function and stress state for trial unknowns y."""
        dg = d0*np.sign(y)*np.abs(y)**n
        # slip resistance, backward Euler (fixed point, contracts very fast).
        # The cap only keeps wild trial iterates finite.
        adg = np.minimum(np.abs(dg), DG_MAX)
        tc = tc0
        for _ in range(30):
            x = 1.0 - tc/ss
            h = h0*np.sign(x)*np.abs(x)**ah
            tc_next = tc0 + A @ (adg*h)
            done = np.max(np.abs(tc_next - tc)) < 1e-12*ss
            tc = tc_next
            if done:
                break
        if np.max(np.abs(dg)) > 0.5:       # absurd trial iterate: reject it
            return None
        Fp = Fp0 + np.tensordot(dg, PFp0, 1)
        detFp = np.linalg.det(Fp)
        if not (detFp > 0 and np.isfinite(detFp)):
            return None
        Fp = Fp/np.cbrt(detFp)
        Fpinv = np.linalg.inv(Fp)
        Fe = F @ Fpinv
        E = 0.5*(Fe.T @ Fe - I3)
        S = (Crot @ E.ravel()).reshape(3, 3)
        tau = np.sum((s @ S)*m, axis=1)
        # elastic energy + dissipation potential: its gradient in dg is r
        phi = 0.5*np.sum(S*E) + np.sum(tc*np.abs(y)**(n + 1))*d0/(1 + p["am"])
        return y*tc - tau, phi, dg, tc, h, Fp, Fpinv, Fe, S, tau

    gd0 = statev[cp.I_GDOT]
    y = np.sign(gd0)*np.abs(gd0/p["g0"])**p["am"]            # start from last rates
    cur = evaluate(y)

    for it in range(60):
        if cur is None:
            raise MaterialError("crystal plasticity: invalid plastic deformation")
        r, phi, dg, tc, h, Fp, Fpinv, Fe, S, tau = cur
        if np.max(np.abs(r)) < 1e-9*p["s0"]:
            break
        # Jacobian dr/dy (the small det(Fp) correction is left out)
        dFe = -Fe @ (PFp0 @ Fpinv)                           # (12,3,3) d Fe / d dg_b
        dE = Fe.T @ dFe
        dE = 0.5*(dE + dE.transpose(0, 2, 1)).reshape(12, 9)
        dtau = Psym @ Crot @ dE.T                            # (12,12) d tau_a / d dg_b
        dtc = A*(h*np.sign(dg))                              # d tauc_a / d dg_b
        ddg = d0*n*np.abs(y)**(n - 1)
        J = np.diag(tc) + (y[:, None]*dtc - dtau)*ddg
        dy = np.linalg.solve(J, -r)
        # backtracking: accept a step that lowers the potential or the residual
        step = 1.0
        for _ in range(40):
            yt = np.clip(y + step*dy, -1.5, 1.5)             # y is about 1 when slipping
            trial = evaluate(yt)
            if trial is not None and (trial[1] < phi or
                                      np.linalg.norm(trial[0]) < (1 - 1e-4*step)*np.linalg.norm(r)):
                break
            step *= 0.5
        else:
            raise MaterialError("crystal plasticity: line search failed")
        y, cur = yt, trial
    else:
        raise MaterialError("crystal plasticity: local Newton did not converge")

    if np.max(np.abs(dg)) > DG_MAX:
        raise MaterialError("crystal plasticity: slip increment too large")

    sigma = Fe @ S @ Fe.T/np.linalg.det(Fe)
    dWp = np.sum(np.abs(tau*dg))
    dev = sigma - np.trace(sigma)/3*I3
    vm = np.sqrt(1.5*np.sum(dev*dev))
    new = statev.copy()
    new[cp.I_FP] = Fp.ravel()
    new[cp.I_GDOT] = dg/dt
    new[cp.I_GACC] = statev[cp.I_GACC] + np.abs(dg)
    new[cp.I_TAUC] = tc
    new[cp.I_PEEQ] = statev[cp.I_PEEQ] + (dWp/vm if vm > 0 else 0.0)
    new[cp.I_WP] = statev[cp.I_WP] + dWp
    return sigma, new, None
