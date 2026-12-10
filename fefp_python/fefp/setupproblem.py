import numpy as np

# Example problem: unit cube, one element, uniaxial stretch in z
# (symmetry on x=0, y=0, z=0). Node and DoF numbers are 0-based.
def setupproblem():
    E = 100.0; v = 0.3; fc = 1.0   # Young's modulus, Poisson's ratio, yield stress
    lstps = 10; uz = 0.05          # load steps, total top-face displacement
    nen = 8; ngp = 8; nels = 1; nodes = 8; nDoF = nodes*3
    # node order matches dershapefunc.py
    coord = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0],
                      [0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=float)
    etopol = np.arange(8).reshape(1, 8)
    fext0 = np.zeros(nDoF)
    fix = np.concatenate([3*np.where(coord[:, 0] == 0)[0],
                          3*np.where(coord[:, 1] == 0)[0] + 1,
                          3*np.where(coord[:, 2] == 0)[0] + 2])
    top = 3*np.where(coord[:, 2] == 1)[0] + 2
    # bc columns: [DoF, prescribed displacement]
    bc = np.vstack([np.column_stack([fix, np.zeros(fix.size)]),
                    np.column_stack([top, uz*np.ones(top.size)])])
    return nels, nodes, nDoF, coord, etopol, fext0, bc, nen, ngp, lstps, E, v, fc
