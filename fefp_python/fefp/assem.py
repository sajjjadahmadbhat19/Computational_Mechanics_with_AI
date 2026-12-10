import numpy as np

def assem(edof, K, Ke):
    for row in np.atleast_2d(edof):
        t = row[1:]
        K[np.ix_(t, t)] += Ke
    return K
