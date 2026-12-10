import numpy as np

def Xsplt(edof, coord, DoF, nen, nel):
    ex = np.zeros((nel, nen)); ey = np.zeros((nel, nen)); ez = np.zeros((nel, nen))
    for i in range(nel):
        # edof[i] = [element number, x0, y0, z0, x1, y1, z1, ...]
        nn = [np.where(DoF[:, 0] == edof[i, 3*j+1])[0][0] for j in range(nen)]
        ex[i, :] = coord[nn, 0]; ey[i, :] = coord[nn, 1]; ez[i, :] = coord[nn, 2]
    return ex, ey, ez
