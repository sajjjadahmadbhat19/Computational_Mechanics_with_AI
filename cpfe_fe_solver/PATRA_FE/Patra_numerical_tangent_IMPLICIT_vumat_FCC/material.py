"""
MATERIAL FILE (the equivalent of Abaqus UMAT). Called once per Gauss point.

    stress, statev_new, ddsdde = umat(F_old, F_new, statev, props, time, dtime)

IN   F_old, F_new : (3,3) deformation gradient at start / end of the increment
     statev       : 1-D array, state at the START of the increment (do not modify)
     props        : dict of material constants
     time, dtime  : time at the start of the increment, and its size
OUT  stress       : (3,3) CAUCHY stress at the end of the increment
     statev_new   : 1-D array, state at the end of the increment
     ddsdde       : None -> the solver computes the tangent numerically (easiest)
                    or a (6,6) tangent in Abaqus' definition (Jaumann rate of
                    Kirchhoff stress / J), order 11,22,33,12,13,23, engineering shear

To stop an increment and retry with a smaller one: raise MaterialError.

Each material is a (umat, props, statev0) triple; statev0 is the initial state.
"""
import numpy as np

I3 = np.eye(3)

class MaterialError(Exception):
    pass


# ----------------------------------------------------------------------------
# 1) Finite strain J2 plasticity, F = Fe Fp, Hencky elasticity, exponential map,
#    isotropic hardening, optional rate dependence.
#    statev = [Cp^-1 (9 entries), equivalent plastic strain]
# ----------------------------------------------------------------------------
J2_STATEV0 = np.append(I3.ravel(), 0.0)

def hardening(alpha, p):
    """Yield stress and its slope. EDIT THIS to change the hardening law."""
    H = p.get("H", 0.0)                          # linear hardening modulus
    Q = p.get("Q", 0.0); b = p.get("b", 0.0)     # Voce saturation
    y = p["sy0"] + H*alpha + Q*(1 - np.exp(-b*alpha))
    dy = H + Q*b*np.exp(-b*alpha)
    return y, dy

def umat_j2(F_old, F_new, statev, props, time, dtime):
    E, nu = props["E"], props["nu"]
    mu = E/(2*(1 + nu)); kappa = E/(3*(1 - 2*nu))
    Cpinv = statev[:9].reshape(3, 3); alpha = statev[9]

    # elastic trial state
    be_tr = F_new @ Cpinv @ F_new.T
    lam2, n = np.linalg.eigh(0.5*(be_tr + be_tr.T))
    eps = 0.5*np.log(lam2)                       # principal elastic log strains
    vol = eps.sum()
    s = 2*mu*(eps - vol/3)                       # trial deviatoric Kirchhoff stress
    q = np.sqrt(1.5*(s @ s))                     # trial von Mises stress

    dg = 0.0
    if q > hardening(alpha, props)[0]*(1 + 1e-10):
        eta = props.get("eta", 0.0)              # viscosity (0 = rate independent)
        m = props.get("m", 1.0)                  # rate exponent
        for _ in range(50):
            y, dy = hardening(alpha + dg, props)
            over, dover = 1.0, 0.0
            if eta > 0:                          # Perzyna-type overstress
                rate = max(eta*dg/dtime, 1e-30)
                over = 1.0 + rate**m
                dover = m*rate**(m - 1)*eta/dtime
            r = q - 3*mu*dg - y*over
            if abs(r) < 1e-12*props["sy0"]:
                break
            dg -= r/(-3*mu - dy*over - y*dover)
            dg = min(max(dg, 1e-16), q/(3*mu))
        else:
            raise MaterialError("return mapping did not converge")
        flow = 1.5*s/q                           # flow direction (principal)
        eps = eps - dg*flow
        s = s*(1 - 3*mu*dg/q)

    tau = (n*(s + kappa*vol)) @ n.T              # Kirchhoff stress
    be = (n*np.exp(2*eps)) @ n.T
    Finv = np.linalg.inv(F_new)
    state_new = np.append((Finv @ be @ Finv.T).ravel(), alpha + dg)
    return tau/np.linalg.det(F_new), state_new, None


# ----------------------------------------------------------------------------
# 2) Compressible neo-Hookean, with an analytical tangent (a template for that)
# ----------------------------------------------------------------------------
VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]

def umat_neohooke(F_old, F_new, statev, props, time, dtime):
    E, nu = props["E"], props["nu"]
    mu = E/(2*(1 + nu)); lam = E*nu/((1 + nu)*(1 - 2*nu))
    J = np.linalg.det(F_new); b = F_new @ F_new.T
    stress = (mu*(b - I3) + lam*np.log(J)*I3)/J
    d = I3
    C = np.array([[lam*d[i, j]*d[k, l] + mu/2*(d[i, k]*b[j, l] + d[i, l]*b[j, k]
                   + b[i, k]*d[j, l] + b[i, l]*d[j, k])
                   for k, l in VOIGT] for i, j in VOIGT])/J
    return stress, statev, C
