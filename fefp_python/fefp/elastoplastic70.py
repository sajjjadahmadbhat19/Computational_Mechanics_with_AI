import numpy as np
from setupproblem import setupproblem
from dershapefunc import dershapefunc
from Xsplt import Xsplt
from VMconst import VMconst
from formBG import formBG
from formDsig import formDsig
from assem import assem
from solveq import solveq


def sym3(eigval, V):
    """Rebuild a symmetric 3x3 tensor from principal values and directions."""
    return sum(eigval[i]*np.outer(V[:, i], V[:, i]) for i in range(3))


NRitmax = 500000; tNRits = 0; gNRits = 0; NRtol = 1e-12
nels, nodes, nDoF, coord, etopol, fext0, bc, nen, ngp, lstps, E, v, fc = setupproblem()
wp, xsi, eta, zet, dNr = dershapefunc(ngp)
cdof = bc[:, 0].astype(int)
edof = np.zeros((nels, nen*3+1), dtype=int)
DoF = np.arange(nDoF).reshape(nodes, 3)
Ktan0 = np.zeros((nDoF, nDoF))
fint = np.zeros(nDoF); rct = np.zeros(nDoF); uvwold = np.zeros(nDoF); uvw = np.zeros(nDoF)
epsEold = np.zeros((6, nels, ngp)); epsE = epsEold.copy(); sig = epsEold.copy()
Fold = np.zeros((3, 3, nels, ngp))

for nel in range(nels):
    edof[nel, 0] = nel
    for node in range(nen):
        edof[nel, 3*node+1:3*node+4] = DoF[etopol[nel, node], :]

ex, ey, ez = Xsplt(edof, coord, DoF, nen, nels)
D = VMconst(np.zeros(6), E, v, fc)[0]
for nel in range(nels):
    ke = np.zeros((nen*3, nen*3))
    JT = dNr @ np.column_stack([ex[nel], ey[nel], ez[nel]])
    for gp in range(ngp):
        Fold[:, :, nel, gp] = np.eye(3)
        J = JT[3*gp:3*gp+3, :]
        B, _ = formBG(np.linalg.solve(J, dNr[3*gp:3*gp+3, :]), nen)
        ke += B.T @ D @ B * np.linalg.det(J) * wp[gp]
    Ktan0 = assem(edof[nel], Ktan0, ke)

NRtol = max(np.max(np.abs(np.concatenate(
    [fext0, Ktan0[np.ix_(cdof, cdof)] @ bc[:, 1]])))*NRtol, 1e-6)
F = Fold.copy()
k = 0
Ktan = Ktan0.copy()



for lstp in range(1, lstps+1):
    fext = (lstp/lstps)*fext0
    oobf = rct + fext - fint
    obfN = 2*NRtol; NRit = 0
    print(f"Load step {lstp}/{lstps}")
    while NRit < NRitmax and obfN > NRtol:
        NRit += 1; tNRits += 1; k += 1; gNRits = max(gNRits, NRit)
        if NRit == 1:
            dduvw, dreact = solveq(Ktan0, oobf, np.column_stack([bc[:, 0], bc[:, 1]/lstps]))
        else:
            dduvw, dreact = solveq(Ktan, oobf, np.column_stack([bc[:, 0], np.zeros(len(bc))]))
        uvw = uvw + dduvw; rct = rct + dreact; duvw = uvw - uvwold
        eu, ev, ew = Xsplt(edof, uvw[DoF], DoF, nen, nels)
        du, dv, dw = Xsplt(edof, duvw[DoF], DoF, nen, nels)
        Ktan = np.zeros((nDoF, nDoF)); fint = np.zeros(nDoF); felem = np.zeros((nen*3, nels))
        for nel in range(nels):
            JT = dNr @ np.column_stack([ex[nel]+eu[nel], ey[nel]+ev[nel], ez[nel]+ew[nel]])
            ke = np.zeros((nen*3, nen*3))
            for gp in range(ngp):
                J = JT[3*gp:3*gp+3, :]
                detJ = np.linalg.det(J)
                dNx = np.linalg.solve(J, dNr[3*gp:3*gp+3, :])
                B, G = formBG(dNx, nen)
                ddF = np.zeros((3, 3))
                for i in range(dNx.shape[1]):
                    ddF += np.outer([du[nel, i], dv[nel, i], dw[nel, i]], dNx[:, i])
                dF = np.linalg.inv(np.eye(3) - ddF)
                F[:, :, nel, gp] = dF @ Fold[:, :, nel, gp]
                e = epsEold[:, nel, gp]
                eps = np.array([[e[0],   e[3]/2, e[5]/2],
                                [e[3]/2, e[1],   e[4]/2],
                                [e[5]/2, e[4]/2, e[2]]])
                ePr, V = np.linalg.eigh(eps)
                Be = sym3(np.exp(2*ePr), V)
                BeTr = dF @ Be @ dF.T
                BePr, V = np.linalg.eigh(BeTr)
                etr = sym3(0.5*np.log(BePr), V)
                epsEtr = np.array([etr[0, 0], etr[1, 1], etr[2, 2],
                                   2*etr[1, 0], 2*etr[2, 1], 2*etr[2, 0]])
                D, kirSig, epsE[:, nel, gp] = VMconst(epsEtr, E, v, fc)
                a, sig[:, nel, gp] = formDsig(BeTr, kirSig, D, F[:, :, nel, gp])
                ke += G.T @ a @ G * detJ * wp[gp]
                felem[:, nel] += B.T @ sig[:, nel, gp] * detJ * wp[gp]
            fint[edof[nel, 1:]] += felem[:, nel]
            Ktan = assem(edof[nel], Ktan, ke)
        oobf = fext + rct - fint
        obfN = np.sqrt(oobf @ oobf)
        print(f"   NR iter {NRit:3d}   residual = {obfN:.3e}")
    uvwold = uvw.copy(); epsEold = epsE.copy(); Fold = F.copy()

# ---- output (the MATLAB script prints nothing) ----
np.set_printoptions(precision=6, suppress=True, linewidth=100)
print(f"\nTotal NR iterations: {tNRits}, max in one step: {gNRits}")
print("\nNodal displacements [ux uy uz]:\n", uvw.reshape(nodes, 3))
print("\nCauchy stress at Gauss point 1 [xx yy zz xy yz zx]:\n", sig[:, 0, 0])
