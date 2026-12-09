"""One material point, uniaxial compression along y. No mesh, no mass, no
inertia: only vumat_crystal_plasticity.py. Put it next to the VUMAT."""
import numpy as np
import vumat_crystal_plasticity as mat

# COPY THE VALUES FROM THE RUN THAT STRAYED (especially psi, theta, phi)
PROPS = dict(C11=170000.0, C12=124000.0, C44=75000.0,
             psi=0.0, theta=0.0, phi=0.0,
             g0=1.0e-3, am=0.012, s0=16.0,
             h0=250.0, s_sat=190.0, ah=2.5, A00=1.0, A01=1.4)
DT = 0.002                       # rerun with 0.001: curves should coincide
RATE, T_END = 0.008 / 12.7, 1000.0

props = np.array([PROPS[k] for k in mat.PROPS_NAMES], dtype=float)
n = int(round(T_END / DT))
state = np.repeat(mat.initial_state(1, props), 3, axis=0)
sig = np.zeros((3, 3, 3))
energy = np.zeros(3)
F_old = np.tile(np.eye(3), (3, 1, 1))
x, dx = np.zeros(2), np.zeros(2)      # lateral log strains (x, z)
d = 1.0e-7
rows = []


def F_of(ly, a):
    return np.diag([np.exp(a[0]), ly, np.exp(a[1])])


for k in range(1, n + 1):
    t = k * DT
    ly = 1.0 - RATE * t
    guess = x + dx
    F = np.array([F_of(ly, guess), F_of(ly, guess + [d, 0]), F_of(ly, guess + [0, d])])
    s, _, _ = mat.vumat(t, DT, props, F_old, F, sig, state, energy)
    r = np.array([s[:, 0, 0], s[:, 2, 2]])
    new = guess - np.linalg.solve((r[:, 1:] - r[:, :1]) / d, r[:, 0])
    F = np.tile(F_of(ly, new), (3, 1, 1))
    s, st, en = mat.vumat(t, DT, props, F_old, F, sig, state, energy)
    sig, state, energy, F_old = s, st, en, F
    dx, x = new - x, new
    if k % 500 == 0 or k == n:
        S = s[0]
        rows.append([t, np.log(ly), S[1, 1], x[0], x[1], S[0, 0], S[2, 2],
                     S[0, 1], S[1, 2], S[0, 2]])
    if k % (n // 20) == 0:
        print("true strain %.3f  stress %.2f" % (np.log(ly), s[0, 1, 1]), flush=True)

np.savetxt("material_point_goss.csv", np.array(rows), delimiter=",", comments="",
           header="t,true_strain,cauchy_yy,true_strain_x,true_strain_z,"
                  "s_xx,s_zz,s_xy,s_yz,s_xz")
