import numpy as np

def dershapefunc(ngp):
    r3 = np.sqrt(3)
    xsi = np.array([-1, -1, 1, 1, -1, -1, 1, 1])/r3
    eta = np.array([-1, -1, -1, -1, 1, 1, 1, 1])/r3
    zet = np.array([-1, 1, 1, -1, -1, 1, 1, -1])/r3
    wp = np.ones(8)
    dNr = np.zeros((ngp*3, 8))
    # natural coordinates of the 8 nodes
    nodal = [(-1, -1, -1), (-1, -1, 1), (1, -1, 1), (1, -1, -1),
             (-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]
    for a, (p, q, r) in enumerate(nodal):
        dNr[0::3, a] = p/8*(1+q*eta)*(1+r*zet)
        dNr[1::3, a] = q/8*(1+p*xsi)*(1+r*zet)
        dNr[2::3, a] = r/8*(1+p*xsi)*(1+q*eta)
    return wp, xsi, eta, zet, dNr
