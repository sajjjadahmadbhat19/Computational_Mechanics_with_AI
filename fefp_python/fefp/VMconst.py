import numpy as np

def VMconst(epsEtr, E, v, fc):
    tol = 1e-15; maxit = 25
    bm1 = np.array([1.0, 1, 1, 0, 0, 0])
    Z = np.zeros((3, 3)); I3 = np.eye(3); I6 = np.eye(6)
    Ce = np.block([[-np.ones((3, 3))*v + (1+v)*I3, Z], [Z, 2*(1+v)*I3]])/E
    De = np.linalg.inv(Ce)
    ddj2 = np.block([[I3 - np.ones((3, 3))/3, Z], [Z, 2*I3]])

    def invariants(epsE):
        sigma = De @ epsE
        s = sigma - sigma[:3].sum()/3*bm1
        j2 = (s @ s + s[3:] @ s[3:])/2
        return sigma, s, j2

    def derivatives(s, j2):
        dj2 = s.copy(); dj2[3:] *= 2
        df = np.sqrt(3)/(2*fc*np.sqrt(j2))*dj2
        ddf = np.sqrt(3)/2/fc*(-np.outer(dj2, dj2)/(2*j2**1.5) + ddj2/np.sqrt(j2))
        return df, ddf

    sigma, s, j2 = invariants(epsEtr)
    f = np.sqrt(3*j2)/fc - 1
    epsE = epsEtr.copy(); Dalg = De
    if f > tol:
        b = np.zeros(7); b[6] = f; itnum = 0; dgam = 0.0
        df, ddf = derivatives(s, j2)
        while itnum < maxit and (np.linalg.norm(b[:6]) > tol or abs(b[6]) > tol):
            itnum += 1
            A = np.block([[I6 + dgam*ddf @ De, df[:, None]],
                          [(df @ De)[None, :], np.zeros((1, 1))]])
            dx = -np.linalg.inv(A) @ b
            epsE = epsE + dx[:6]; dgam += dx[6]
            sigma, s, j2 = invariants(epsE)
            df, ddf = derivatives(s, j2)
            b = np.append(epsE - epsEtr + dgam*df, np.sqrt(3*j2)/fc - 1)
        B = np.linalg.inv(np.block([[Ce, I6], [dgam*ddf, -I6]]))
        B11 = B[:6, :6]; B12 = B[:6, 6:]
        den = np.concatenate([df, np.zeros(6)]) @ B @ np.concatenate([np.zeros(6), df])
        Dalg = B11 - (B12 @ np.outer(df, df) @ B11)/den
    return Dalg, sigma, epsE
