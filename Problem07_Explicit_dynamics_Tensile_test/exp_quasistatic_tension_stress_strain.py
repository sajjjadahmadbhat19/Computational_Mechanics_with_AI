from dolfin import *
import numpy as np

# =========================================================
# QUASI-STATIC TENSILE TEST BY EXPLICIT DYNAMICS
# Same domain / material / element / lumped-mass scheme as
# the vibration script. What changes is the loading and the
# time scale, so that kinetic energy stays negligible.
# (Serial run assumed: get_local() is used throughout.)
# =========================================================

# =========================================================
# 1. THREE-DIMENSIONAL MESH  (unchanged)
# =========================================================

L = 1.0
H = 0.2
W = 0.2

nx = 30
ny = 6
nz = 6

mesh = BoxMesh(Point(0.0, 0.0, 0.0), Point(L, H, W), nx, ny, nz)

V = VectorFunctionSpace(mesh, "CG", 1)

# P1 tets: grad(u) is constant per element, so degree-1 quadrature is exact
dxq = dx(metadata={"quadrature_degree": 1})

# =========================================================
# 2. MATERIAL PARAMETERS  (unchanged)
# =========================================================

rho0 = 1000.0
E = 1.0e6
nu = 0.30

mu = E / (2.0 * (1.0 + nu))
lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

# =========================================================
# 3. TEST PARAMETERS
# =========================================================

# "uniaxial": symmetry planes x=0, y=0, z=0 + displacement on x=L.
#             Homogeneous uniaxial stress, free lateral contraction,
#             directly comparable with the analytical solution.
# "clamped" : both ends fully gripped (u=0 left; u=(U,0,0) right).
#             Realistic grips, non-uniform stress near the ends.
GRIP = "uniaxial"

strain_max = 0.20            # final engineering strain
U_max = strain_max * L       # final end displacement

T = 1.0                      # total loading time (see note below)

# Fractional damping on the first axial mode (mass-proportional).
# Keep small: it biases the force by roughly alpha*rho*V_end*L/2.
# 0.0 is allowed; the smooth ramp already excites very little.
xi = 0.02

n_frames = 100               # XDMF frames
n_diag = 20                  # diagnostics (energies, reaction) every n_diag steps

# Smooth load curve: quintic "smoothstep".
# U, dU/dt and d2U/dt2 are all zero at t=0 and t=T, so no shock is
# introduced and the end velocity is only 1.875*U_max/T at peak.
def U_of_t(t):
    s = min(max(t / T, 0.0), 1.0)
    return U_max * s**3 * (10.0 - 15.0 * s + 6.0 * s**2)

# =========================================================
# 4. FINITE-STRAIN KINEMATICS + NEO-HOOKEAN  (unchanged)
# =========================================================

u_current = Function(V)
v = TestFunction(V)

I = Identity(3)
F = I + grad(u_current)
C = F.T * F
J = det(F)

psi = 0.5 * mu * (tr(C) - 3.0) - mu * ln(J) + 0.5 * lmbda * ln(J)**2

P = mu * (F - inv(F).T) + lmbda * ln(J) * inv(F).T

F_int_form = inner(P, grad(v)) * dxq
energy_form = psi * dxq
badJ_form = conditional(le(J, 0.0), 1.0, 0.0) * dxq

# ---------------------------------------------------------
# Cauchy (true) stress from the first Piola-Kirchhoff stress:
#   sigma = (1/J) * P * F^T
# For P1 elements F is constant per element, so sigma is exactly
# element-wise constant -> store it in DG0 (no projection error).
# ---------------------------------------------------------
sigma = (1.0 / J) * P * F.T

Q = FunctionSpace(mesh, "DG", 0)
q = TestFunction(Q)
cell_vol = assemble(q * dx).get_local()      # reference cell volumes

stress_comps = [
    ("Cauchy_xx", 0, 0),
    ("Cauchy_yy", 1, 1),
    ("Cauchy_zz", 2, 2),
    ("Cauchy_xy", 0, 1),
    ("Cauchy_yz", 1, 2),
    ("Cauchy_xz", 0, 2),
]
stress_forms = [sigma[i, j] * q * dxq for (_, i, j) in stress_comps]
stress_fns = []
for name, _, _ in stress_comps:
    fn = Function(Q)
    fn.rename(name, name)
    stress_fns.append(fn)

# Volume-averaged true stress sigma_xx over the CURRENT volume (for the curve)
true_xx_form = J * sigma[0, 0] * dxq
cur_vol_form = J * dxq

# =========================================================
# 5. LUMPED MASS  (unchanged)
# =========================================================

one = Constant((1.0, 1.0, 1.0))
mass = assemble(rho0 * inner(v, one) * dx).get_local()

if np.any(mass <= 0.0):
    raise RuntimeError("Non-positive lumped mass!")

# =========================================================
# 6. BOUNDARY CONDITIONS
# =========================================================

def left_boundary(x, on_boundary):
    return on_boundary and near(x[0], 0.0)

def right_boundary(x, on_boundary):
    return on_boundary and near(x[0], L)

def ymin_boundary(x, on_boundary):
    return on_boundary and near(x[1], 0.0)

def zmin_boundary(x, on_boundary):
    return on_boundary and near(x[2], 0.0)

if GRIP == "uniaxial":
    bcs_fixed = [
        DirichletBC(V.sub(0), Constant(0.0), left_boundary),
        DirichletBC(V.sub(1), Constant(0.0), ymin_boundary),
        DirichletBC(V.sub(2), Constant(0.0), zmin_boundary),
    ]
    u_right = Constant(0.0)
    bc_right = DirichletBC(V.sub(0), u_right, right_boundary)

    def set_U(val):
        u_right.assign(val)

elif GRIP == "clamped":
    bcs_fixed = [DirichletBC(V, Constant((0.0, 0.0, 0.0)), left_boundary)]
    u_right = Constant((0.0, 0.0, 0.0))
    bc_right = DirichletBC(V, u_right, right_boundary)

    def set_U(val):
        u_right.assign(Constant((val, 0.0, 0.0)))

else:
    raise ValueError("GRIP must be 'uniaxial' or 'clamped'")

bcs_all = bcs_fixed + [bc_right]

# x-dofs on the loaded face -> reaction force
x_dofs = set(V.sub(0).dofmap().dofs())
right_x_dofs = np.array(
    sorted(set(bc_right.get_boundary_values().keys()) & x_dofs), dtype=int
)

# =========================================================
# 7. TIME DISCRETIZATION
# =========================================================

c_d = np.sqrt((lmbda + 2.0 * mu) / rho0)
h = mesh.hmin()

# Stability: 0.2 h/c (vs 0.1 in the vibration case) is still conservative
# for tets with lumped mass; the stretch only makes the material stiffer
# in places, so keep a margin.
dt = 0.2 * h / c_d
num_steps = int(np.ceil(T / dt))
dt = T / num_steps
dt2 = dt**2

# Quasi-static check: loading time vs. axial wave transit / first period
t_transit = L / c_d
omega1 = np.pi * c_d / L          # first axial mode, both ends held
alpha = 2.0 * xi * omega1         # Rayleigh mass-proportional coefficient
a_half = 0.5 * alpha * dt

print("--------------------------------------------")
print("3D FINITE-STRAIN EXPLICIT QUASI-STATIC TENSION")
print("--------------------------------------------")
print("Grip type          :", GRIP)
print("Wave speed         :", c_d)
print("Mesh size          :", h)
print("Time step          :", dt)
print("Number of steps    :", num_steps)
print("Load time T        :", T)
print("Wave transit L/c   :", t_transit)
print("T / (L/c)          :", T / t_transit, "(want >> 1, ideally > 20)")
print("Peak end speed     :", 1.875 * U_max / T, "m/s  (should be << c_d)")
print("Damping alpha      :", alpha)

# =========================================================
# 8. INITIAL CONDITIONS
# =========================================================
# Start at rest in the reference configuration. U(0)=U'(0)=U''(0)=0,
# so a_0 = 0 and u_{-1} = u_0 = 0 is consistent.

ndof = V.dim()
u_nm1 = np.zeros(ndof)
u_n = np.zeros(ndof)

u_np1 = Function(V)
set_U(0.0)

F_int = assemble(F_int_form)   # reused every step

# =========================================================
# 9. OUTPUT
# =========================================================

xdmf = XDMFFile(mesh.mpi_comm(), "3D_Quasistatic_Tension.xdmf")
xdmf.parameters["flush_output"] = True
xdmf.parameters["functions_share_mesh"] = True
u_current.rename("Displacement", "Displacement")

out_every = max(1, num_steps // n_frames)

def write_frame(t):
    """Write displacement and the 6 Cauchy stress components at time t."""
    xdmf.write(u_current, t)
    for fn, form in zip(stress_fns, stress_forms):
        fn.vector().set_local(assemble(form).get_local() / cell_vol)
        fn.vector().apply("insert")
        xdmf.write(fn, t)

area = H * W
history = []

# Analytical uniaxial solution for this exact W(F):
# solve P_yy = 0 for the lateral stretch, return P_xx.
def analytical_uniaxial(lam):
    """Returns (engineering stress P_xx, Cauchy stress sigma_xx)."""
    if lam <= 1.0:
        return 0.0, 0.0
    from scipy.optimize import brentq

    def f(lt):
        Jl = lam * lt**2
        return mu * (lt - 1.0 / lt) + lmbda * np.log(Jl) / lt

    lt = brentq(f, 0.3, 1.0)
    Jl = lam * lt**2
    P11 = mu * (lam - 1.0 / lam) + lmbda * np.log(Jl) / lam
    return P11, P11 * lam / Jl          # sigma = P F^T / J

# =========================================================
# 10. CENTRAL DIFFERENCE LOOP
# =========================================================

for n in range(num_steps):

    t = n * dt

    # Current configuration
    u_current.vector().set_local(u_n)
    u_current.vector().apply("insert")

    # Internal force (no body force in this test)
    assemble(F_int_form, tensor=F_int)
    f_int = F_int.get_local()

    # Acceleration (constrained dofs are overwritten by the BCs below)
    acc = -f_int / mass

    # Central difference with mass-proportional damping:
    # (1 + a dt/2) u_{n+1} = 2 u_n - (1 - a dt/2) u_{n-1} + dt^2 a_n
    u_new = (
        2.0 * u_n - (1.0 - a_half) * u_nm1 + dt2 * acc
    ) / (1.0 + a_half)

    u_np1.vector().set_local(u_new)
    u_np1.vector().apply("insert")

    # Prescribed displacement at t_{n+1}
    set_U(U_of_t((n + 1) * dt))
    for bc in bcs_all:
        bc.apply(u_np1.vector())

    u_new = u_np1.vector().get_local()

    # ---------------- diagnostics at t_n ----------------
    if n % n_diag == 0 or n == num_steps - 1:

        vel = (u_new - u_nm1) / (2.0 * dt)
        KE = 0.5 * np.sum(mass * vel**2 * 1.0)
        IE = assemble(energy_form)

        R = np.sum(f_int[right_x_dofs])        # reaction force
        Ueng = U_of_t(t)
        lam = 1.0 + Ueng / L
        sig_num = R / area                      # engineering stress (P_xx)
        if GRIP == "uniaxial":
            sig_ana, true_ana = analytical_uniaxial(lam)
        else:
            sig_ana, true_ana = np.nan, np.nan

        true_num = assemble(true_xx_form) / assemble(cur_vol_form)

        history.append([t, Ueng, Ueng / L, R, sig_num, sig_ana, KE, IE,
                        true_num, true_ana])

        if assemble(badJ_form) > 1.0e-14:
            raise RuntimeError("Element inversion detected at time " + str(t))

    if n % out_every == 0:
        write_frame(t)

    if n % 500 == 0:
        h_ = history[-1]
        print("Step: %6d  t: %.4f  strain: %.4f  KE/IE: %.2e"
              % (n, t, h_[2], h_[6] / max(h_[7], 1e-30)))

    # Rotate time levels
    u_nm1 = u_n
    u_n = u_new

# Final state
u_current.vector().set_local(u_n)
u_current.vector().apply("insert")
write_frame(T)
xdmf.close()

# =========================================================
# 11. POST-PROCESSING
# =========================================================

hist = np.array(history)
np.savetxt(
    "tension_history.csv",
    hist,
    delimiter=",",
    header=("t,U,strain,reaction_force,eng_stress_num,eng_stress_analytical,"
            "KE,IE,cauchy_xx_num,cauchy_xx_analytical"),
    comments="",
)

# Quasi-static criterion: KE/IE small once the strain energy is non-trivial
mask = hist[:, 7] > 0.01 * hist[:, 7].max()
ratio = hist[mask, 6] / hist[mask, 7]

print("--------------------------------------------")
print("Max KE/IE (after 1%% of peak IE): %.3e" % ratio.max())
print("   -> quasi-static if below ~1e-2 (ideally 1e-3)")
if GRIP == "uniaxial":
    m = hist[:, 4] > 0.0
    rel = np.abs(hist[m, 4] - hist[m, 5]) / hist[m, 5]
    print("Max rel. error vs analytical P_xx: %.3e" % rel.max())
print("Final strain: %.4f   Final stress: %.4e Pa" % (hist[-1, 2], hist[-1, 4]))
print("History written to tension_history.csv")

# =========================================================
# 12. STRESS-STRAIN CURVE
# =========================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

kPa = 1.0e3
eps = hist[:, 2]

# dense analytical curve for the uniaxial case
if GRIP == "uniaxial":
    eps_d = np.linspace(0.0, strain_max, 200)
    ana = np.array([analytical_uniaxial(1.0 + e) for e in eps_d])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

# (a) engineering (nominal) stress: reaction force / initial area
ax[0].plot(eps, hist[:, 4] / kPa, "o", ms=4, mfc="none", label="Simulation")
if GRIP == "uniaxial":
    ax[0].plot(eps_d, ana[:, 0] / kPa, "k-", lw=1.2, label="Analytical")
ax[0].set_xlabel("Engineering strain  [-]")
ax[0].set_ylabel(r"Engineering stress  $P_{xx}$  [kPa]")
ax[0].set_title("Engineering stress-strain")

# (b) true stress: volume-averaged Cauchy sigma_xx
ax[1].plot(eps, hist[:, 8] / kPa, "o", ms=4, mfc="none", label="Simulation")
if GRIP == "uniaxial":
    ax[1].plot(eps_d, ana[:, 1] / kPa, "k-", lw=1.2, label="Analytical")
ax[1].set_xlabel("Engineering strain  [-]")
ax[1].set_ylabel(r"Cauchy stress  $\sigma_{xx}$  [kPa]")
ax[1].set_title("True (Cauchy) stress-strain")

for a in ax:
    a.grid(alpha=0.3)
    a.legend()

fig.tight_layout()
fig.savefig("stress_strain.png", dpi=200)
plt.close(fig)

print("Stress-strain plot written to stress_strain.png")
print("3D simulation completed.")
