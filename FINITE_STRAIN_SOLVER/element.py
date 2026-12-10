"""8-node brick, updated Lagrangian, optional F-bar (against volumetric locking).
You should not need to edit this to solve a new problem."""
import numpy as np
from dershapefunc import dershapefunc
from material import MaterialError, VOIGT, I3

wp, xsi, eta, zet, dNr = dershapefunc(8)
NODAL = [(-1,-1,-1), (-1,-1,1), (1,-1,1), (1,-1,-1), (-1,1,-1), (-1,1,1), (1,1,1), (1,1,-1)]
dN0 = np.array([[p/8, q/8, r/8] for p, q, r in NODAL]).T      # derivatives at centre

def gradients(X, dNdxi):
    """Shape function gradients w.r.t. coordinates X (8,3), and det J."""
    J = dNdxi @ X
    detJ = np.linalg.det(J)
    if detJ <= 0:
        raise MaterialError("inverted element")
    return np.linalg.solve(J, dNdxi), detJ

def G_matrix(dNx):
    """vec(grad u) = G @ ue, with vec ordered 11,12,13,21,22,23,31,32,33."""
    G = np.zeros((9, 24))
    for i in range(3):
        G[3*i:3*i+3, i::3] = dNx
    return G

def spatial_tangent(call, F, stress, ddsdde):
    """9x9 tangent a_ijkl = (1/J) d(tau_ij)/d(l_kl) - sigma_il delta_jk."""
    J = np.linalg.det(F)
    A = np.zeros((3, 3, 3, 3))
    if ddsdde is None:                              # perturb F numerically
        h = 1e-7
        for k in range(3):
            for l in range(3):
                Fp = F.copy(); Fp[k] += h*F[l]
                sp = call(Fp)[0]
                A[:, :, k, l] = (np.linalg.det(Fp)*sp - J*stress)/(h*J)
    else:                                           # convert Abaqus-type tangent
        for a, (i, j) in enumerate(VOIGT):
            for b, (k, l) in enumerate(VOIGT):
                for p in {(i, j), (j, i)}:
                    for q in {(k, l), (l, k)}:
                        A[p + q] = ddsdde[a, b]
        s = stress
        A += 0.5*(np.einsum('ik,lj->ijkl', I3, s) - np.einsum('il,kj->ijkl', I3, s)
                  - np.einsum('ik,jl->ijkl', s, I3) + np.einsum('il,jk->ijkl', s, I3))
    A -= np.einsum('il,jk->ijkl', stress, I3)
    return A.reshape(9, 9)

def element(X, u, un, statev, material, time, dtime, fbar):
    """X: reference nodes (8,3); u, un: new / old displacements (8,3);
    statev: (8,nstate) at start of increment. Returns fe, Ke, new state, stresses."""
    umat, props, _ = material
    fe = np.zeros(24); Ke = np.zeros((24, 24))
    state_new = np.zeros_like(statev); stresses = np.zeros((8, 3, 3))
    x, xn = X + u, X + un

    if fbar:                                        # centre-point values
        F0 = (gradients(X, dN0)[0] @ x).T
        F0n = (gradients(X, dN0)[0] @ xn).T
        J0, J0n = np.linalg.det(F0), np.linalg.det(F0n)
        if J0 <= 0:
            raise MaterialError("inverted element")
        G0 = G_matrix(gradients(x, dN0)[0])

    for g in range(8):
        dN = dNr[3*g:3*g+3]
        dNX, _ = gradients(X, dN)
        dNx, detj = gradients(x, dN)
        F = (dNX @ x).T; Fn = (dNX @ xn).T
        if fbar:
            F = F*np.cbrt(J0/np.linalg.det(F)); Fn = Fn*np.cbrt(J0n/np.linalg.det(Fn))

        call = lambda Fnew: umat(Fn, Fnew, statev[g].copy(), props, time, dtime)
        sig, state_new[g], ddsdde = call(F)
        stresses[g] = sig
        a = spatial_tangent(call, F, sig, ddsdde)

        G = G_matrix(dNx); dv = detj*wp[g]
        fe += G.T @ sig.ravel()*dv
        Ke += G.T @ a @ G*dv
        if fbar:                                    # extra F-bar stiffness
            one = I3.ravel()
            q = np.outer(a @ one, one)/3 - 2/3*np.outer(sig.ravel(), one)
            Ke += G.T @ q @ (G0 - G)*dv
    return fe, Ke, state_new, stresses
