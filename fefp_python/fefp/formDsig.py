import numpy as np
from parDerGen import parDerGen

def formDsig(Be, kirSig, D, F):
    sig = kirSig / np.linalg.det(F)
    BePr, BeVec = np.linalg.eigh(Be)
    L = parDerGen(Be, BeVec, BePr, np.log(BePr), 1.0/BePr)
    b = Be.ravel(order='F')      # b[0..8] is MATLAB's Be(1..9)
    s = sig
    S = np.zeros((9, 9)); B = np.zeros((9, 9))
    B[0, [0, 3, 8]] = 2*b[[0, 1, 2]]
    B[1, [1, 4, 5]] = 2*b[[4, 3, 5]]
    B[2, [2, 6, 7]] = 2*b[[8, 7, 6]]
    B[3, [0, 1, 3, 4, 5, 8]] = b[[3, 1, 4, 0, 2, 5]]; B[4, :] = B[3, :]
    B[5, [1, 2, 4, 5, 6, 7]] = b[[7, 5, 6, 8, 4, 3]]; B[6, :] = B[5, :]
    B[7, [0, 2, 3, 6, 7, 8]] = b[[6, 2, 7, 1, 0, 8]]; B[8, :] = B[7, :]
    S[0, [0, 3, 8]] = s[[0, 3, 5]]; S[1, [1, 4, 5]] = s[[1, 3, 4]]
    S[2, [2, 6, 7]] = s[[2, 4, 5]]; S[3, [1, 4, 5]] = s[[3, 0, 5]]
    S[4, [0, 3, 8]] = s[[3, 1, 4]]; S[5, [2, 6, 7]] = s[[4, 1, 3]]
    S[6, [1, 4, 5]] = s[[4, 5, 2]]; S[7, [0, 3, 8]] = s[[5, 4, 2]]
    S[8, [2, 6, 7]] = s[[5, 3, 0]]
    i = [0, 1, 2, 3, 3, 4, 4, 5, 5]
    D9 = D[np.ix_(i, i)]
    a = 1.0/(2*np.linalg.det(F)) * D9 @ L @ B - S
    return a, sig
