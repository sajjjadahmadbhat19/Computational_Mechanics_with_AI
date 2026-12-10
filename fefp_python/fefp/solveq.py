import numpy as np

def solveq(K, f, bc):
    cdof = bc[:, 0].astype(int)
    fdof = np.delete(np.arange(K.shape[0]), cdof)
    d = np.zeros(K.shape[0])
    s = np.linalg.solve(K[np.ix_(fdof, fdof)],
                        f[fdof] - K[np.ix_(fdof, cdof)] @ bc[:, 1])
    d[cdof] = bc[:, 1]
    d[fdof] = s
    R = K @ d - f
    return d, R
