import numpy as np

def parDerGen(X, eV, eP, yP, yd):
    tol = 1e-9
    Is = np.diag([1, 1, 1, 0.5, 0.5, 0.5])
    bm1 = np.array([1.0, 1, 1, 0, 0, 0])
    X1, X2, X3, _, X5, X6, X7, _, X9 = X.ravel(order='F')  # MATLAB X(1..9)
    e1, e2, e3 = eP
    if abs(e1) < tol and abs(e2) < tol and abs(e3) < tol:
        L = Is
    elif abs(e1-e2) < tol and abs(e1-e3) < tol:
        L = yd[0]*Is
    elif abs(e1-e2) < tol or abs(e2-e3) < tol or abs(e1-e3) < tol:
        x = np.array([X1, X5, X9, X2, X6, X7])
        s1 = (yP[0]-yP[2])/(e1-e3)**2 - yd[2]/(e1-e3)
        s2 = 2*e3*(yP[0]-yP[2])/(e1-e3)**2 - (e1+e3)/(e1-e3)*yd[2]
        s3 = 2*(yP[0]-yP[2])/(e1-e3)**3 - (yd[0]+yd[2])/(e1-e3)**2
        s4 = e3*s3
        s5 = e3**2*s3
        dX2dX = np.array([
            [2*X1, 0,    0,    X2,        0,         X3],
            [0,    2*X5, 0,    X2,        X6,        0],
            [0,    0,    2*X9, 0,         X6,        X3],
            [X2,   X2,   0,    (X1+X5)/2, X3/2,      X6/2],
            [0,    X6,   X6,   X3/2,      (X5+X9)/2, X2/2],
            [X3,   0,    X3,   X6/2,      X2/2,      (X1+X9)/2]])
        L = (s1*dX2dX - s2*Is - s3*np.outer(x, x)
             + s4*(np.outer(x, bm1) + np.outer(bm1, x)) - s5*np.outer(bm1, bm1))
    else:
        D = [(e1-e2)*(e1-e3), (e2-e1)*(e2-e3), (e3-e1)*(e3-e2)]
        alfa = 0.0; bta = 0.0; g = np.zeros(3); eD = np.zeros((6, 3))
        detX = np.linalg.det(X)
        for i in range(3):
            alfa += yP[i]*eP[i]/D[i]
            bta += yP[i]/D[i]*detX
            for j in range(3):
                g[i] += yP[j]*eP[j]/D[j]*(detX/eP[j] - eP[i]**2)/eP[i]**2
            esq = np.outer(eV[:, i], eV[:, i])
            eD[:, i] = [esq[0, 0], esq[1, 1], esq[2, 2], esq[0, 1], esq[1, 2], esq[2, 0]]
        y1, y2, _, _, y5, y6, y7, _, y9 = np.linalg.inv(X).ravel(order='F')
        Ib = np.array([
            [y1**2, y2**2, y7**2, y1*y2, y2*y7, y1*y7],
            [y2**2, y5**2, y6**2, y5*y2, y5*y6, y2*y6],
            [y7**2, y6**2, y9**2, y6*y7, y9*y6, y9*y7],
            [y1*y2, y5*y2, y6*y7, (y1*y5+y2**2)/2, (y2*y6+y5*y7)/2, (y1*y6+y2*y7)/2],
            [y2*y7, y5*y6, y9*y6, (y2*y6+y5*y7)/2, (y9*y5+y6**2)/2, (y9*y2+y6*y7)/2],
            [y1*y7, y2*y6, y9*y7, (y1*y6+y2*y7)/2, (y9*y2+y6*y7)/2, (y9*y1+y7**2)/2]])
        L = alfa*Is - bta*Ib
        for i in range(3):
            L = L + (yd[i]+g[i])*np.outer(eD[:, i], eD[:, i])
    k = [0, 1, 2, 3, 3, 4, 4, 5, 5]
    return L[np.ix_(k, k)]
