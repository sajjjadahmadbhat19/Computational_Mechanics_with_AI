import numpy as np

def formBG(dNx, nen):
    B = np.zeros((6, nen*3))
    B[0, 0::3] = dNx[0, :]
    B[1, 1::3] = dNx[1, :]
    B[2, 2::3] = dNx[2, :]
    B[3, 0::3] = dNx[1, :]
    B[3, 1::3] = dNx[0, :]
    B[4, 1::3] = dNx[2, :]
    B[4, 2::3] = dNx[1, :]
    B[5, 0::3] = dNx[2, :]
    B[5, 2::3] = dNx[0, :]
    G = np.zeros((9, nen*3))
    G[0:3, :] = B[0:3, :]
    G[3, 0::3] = dNx[1, :]
    G[4, 1::3] = dNx[0, :]
    G[5, 1::3] = dNx[2, :]
    G[6, 2::3] = dNx[1, :]
    G[7, 2::3] = dNx[0, :]
    G[8, 0::3] = dNx[2, :]
    return B, G
