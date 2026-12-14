import importlib

import numpy as np

# =========================================================
# QUASI-STATIC TENSILE TEST BY EXPLICIT DYNAMICS
#
# DRIVER ONLY. The material response lives in its own VUMAT-style
# file (contract in vumat_neo_hookean.py; phenomenological crystal plasticity
# in vumat_crystal_plasticity.py, dislocation-density based crystal plasticity
# in vumat_dd_crystal_plasticity.py).
#
# Per step:   u_n -> F -> vumat(t, dt, F_old, F_new, history) -> Cauchy
#             sigma -> P = J sigma F^-T -> nodal forces -> central difference.
# The material may be plastic (history in `state`) and rate dependent
# (it receives t and dt every call).
# (Serial run assumed.)
# =========================================================

# =========================================================
# 0. CASE: material, properties, geometry, loading
# =========================================================
#
# Rate-dependent plastic materials are not time-scalable: the loading rate
# is part of the answer, so T / strain_rate must be the PHYSICAL ones.
# What is free is the density used for the lumped mass (mass scaling):
# the explicit dt ~ 0.2 h / sqrt(M/rho) is far too small for a 1e-3 1/s
# test with real density. `rho` below is that numerical density; the
# result is only as good as the quasi-static check at the end (KE/IE).

CASE = "crystal_mg_dd_c_implicit"   # "crystal_mg_dd_c_implicit" | "crystal_mg_dd_a_implicit" | "crystal_mg_dd_c" | "crystal_mg_dd_a" | "crystal_ta_dd_implicit" | "crystal_ta_dd" | "crystal_cu_dd" | "crystal_cu" | "neo_hookean"

CASES = {
    # ---- BCC tantalum single crystal, dislocation-density model, 298 K --
    # Constants of rho-CP bcc_props.in (mm, N, s, MPa, K). 24 slip systems.
    "crystal_ta_dd": dict(
        material="vumat_dd_crystal_plasticity_bcc",
        props=dict(
            # elasticity at 0 K, slopes per kelvin, orientation
            C11=268200.0, C12=159600.0, C44=87100.0,
            dC11_dT=24.0, dC12_dT=11.0, dC44_dT=15.0,
            psi=0.0, theta=0.0, phi=0.0,
            G=87100.0, dG_dT=15.0, b=2.8622e-7,
            rho_mob0=1.5e5, rho_imm0=1.5e5, rho_min=1.0e2,
            alpha=0.3, A_self=1.0, A_lat=0.1,
            tau0=24.0, k_HP=0.0, d_grain=55.0,
            gdot0=1.73e7, c_dF=0.2, temp=298.0, k_B=1.3806503e-20,
            p=0.28, q=1.38, s_t=386.0, gdot_floor=1.0e-18,
            k_bs1=0.0, k_bs2=0.0,
            k_mul=0.05, k_trap=0.045, k_ann=2.0, R_c=1.488e-6, k_dyn=20.0,
            h_lat=0.0),
        rho=4.0e2, rho_real=16.65e-9,
        geom=dict(L=1.0, H=1.0, W=1.0, nx=1, ny=1, nz=1),   # unit cube, 1 C3D8
        load=dict(kind="constant_rate", strain_max=1.00,
                  strain_rate=1.0e-3, t_ramp=5.0),
        xi=0.0,
        dt_max=0.004,          # limit for the explicit slip/density update [s]
        state_output=("PEEQ", "Wp", "rhom_total", "rhoi_total"),
    ),
    # ---- hyperelastic regression case (SI units) ------------------------
    "neo_hookean": dict(
        material="vumat_neo_hookean",
        props={"E": 1.0e6, "nu": 0.30},
        rho=1000.0, rho_real=1000.0,
        geom=dict(L=1.0, H=0.2, W=0.2, nx=30, ny=6, nz=6),
        load=dict(kind="smoothstep", strain_max=0.20, T=1.0),
        xi=0.02,
    ),
    # ---- FCC copper single crystal, tension along x (mm, N, s, MPa) -----
    # Kalidindi-Bronkhorst-Anand OFHC Cu constants. Euler angles 0,0,0 put
    # <100> along x: 8 equivalent systems, homogeneous with the symmetry BCs.
    # Other orientations make the symmetry planes act as a constraint (shear
    # coupling) and the field is no longer homogeneous.
    "crystal_cu": dict(
        material="vumat_crystal_plasticity",
        props=dict(C11=168400.0, C12=121400.0, C44=75400.0,
                   psi=0.0, theta=0.0, phi=0.0,
                   g0=1.0e-3, am=0.012, s0=16.0,
                   h0=180.0, s_sat=148.0, ah=2.25, A00=1.0, A01=1.4),
        rho=4.0e4, rho_real=8.96e-9,
        geom=dict(L=1.0, H=1.0, W=1.0, nx=1, ny=1, nz=1),   # unit cube, 1 C3D8
        # nominal strain rate 1e-3 1/s, constant after a smooth ramp-in
        load=dict(kind="constant_rate", strain_max=1.00,
                  strain_rate=1.0e-3, t_ramp=5.0),
        # no Rayleigh damping: it adds ~ xi*pi*c*rho*v to the stress, and
        # with a mass-scaled rho that is no longer small
        xi=0.0,
        state_output=("PEEQ", "Wp"),
    ),
    # ---- same test, dislocation-density based model (mm, N, s, MPa, K) --
    # Values are those hard coded in vumat_DD_COPPER_THEFINALONE_CLEANED.for;
    # elastic constants and Euler angles as in "crystal_cu".
    "crystal_cu_dd": dict(
        material="vumat_dd_crystal_plasticity",
        props=dict(
            # elasticity and orientation
            C11=168400.0, C12=121400.0, C44=75400.0,
            psi=0.0, theta=0.0, phi=0.0,
            # shear modulus of the dislocation terms [MPa], Burgers vector [mm]
            G=4.15e4, b=2.56e-7,
            # densities per slip system [1/mm^2]
            rho_mob0=5.0e5, rho_imm0=5.0e5, rho_min=1.0e2,
            # slip resistance: Taylor + friction + Hall-Petch (d_grain [mm])
            alpha=0.2, A_self=1.0, A_lat=0.1,
            tau0=0.0, k_HP=0.0, d_grain=10.0,
            # flow rule: dF = c_dF G b^3, k_B in N mm/K, s_t [MPa]
            gdot0=4.0e6, c_dF=0.25, temp=300.0, k_B=1.3806503e-20,
            p=0.35, q=1.3, s_t=38.0, gdot_floor=1.0e-18,
            # back stress
            k_bs1=1100.0, k_bs2=1000.0,
            # density evolution (R_c [mm])
            k_mul=0.13, k_trap=0.12, k_ann=2.0, R_c=1.536e-6, k_dyn=40.0,
            h_lat=0.0),
        # 4.0e2, not 4.0e4: with the heavier mass inertia overshoots the yield
        # region (eng. stress 38% high at strain 5e-4). dt is set by dt_max, so
        # the lighter mass costs nothing.
        rho=4.0e2, rho_real=8.96e-9,
        geom=dict(L=1.0, H=1.0, W=1.0, nx=1, ny=1, nz=1),   # unit cube, 1 C3D8
        load=dict(kind="constant_rate", strain_max=1.00,
                  strain_rate=1.0e-3, t_ramp=5.0),
        xi=0.0,
        dt_max=0.004,          # limit for the explicit slip/density update [s]
        state_output=("PEEQ", "Wp", "rhom_total", "rhoi_total"),
    ),
}

# same test and properties, implicit (Newton-Raphson) constitutive update
CASES["crystal_ta_dd_implicit"] = dict(
    CASES["crystal_ta_dd"], material="vumat_dd_crystal_plasticity_bcc_implicit")

# ---- HCP magnesium single crystal, dislocation density + twinning, 300 K --
# rho-CP Mg_props.in (mm, N, s, MPa, K). One column per slip family.
_MG_FAMILY = """
name      basal      prism      pyr_a      pyr_ca
b         3.21e-7    3.21e-7    6.12e-7    6.12e-7
gdot0     1.0        1.0e-2     40.0       1.0e-3
c_dF      0.11       0.2        1.43       0.1
p         0.2        0.2        0.3        0.2
q         1.7        1.7        1.5        1.7
tau0      2.0        21.0       50.0       38.0
k_HP      0.0        0.0        0.0        0.0
d_grain   50.0       50.0       50.0       50.0
s_t       5.0        21.0       100.0      5.0
p0        1.0        1.0        1.0        1.0
alpha     0.35       0.535      0.35       0.35
k_trap    0.0015     0.98       0.8        3.4
A_lat     0.2        0.2        0.2        0.2
rho_mob0  1.0e4      1.0e4      1.0e4      1.0e4
rho_imm0  1.0e4      1.0e4      1.0e4      1.0e4
d_disl0   5.0e-5     5.0e-5     5.0e-5     5.0e-5
k_mul     0.0017     1.0        1.0        3.5
R_c       1.9386e-6  1.9386e-6  1.9386e-6  3.6462e-6
k_ann     1.0        1.0        1.0        1.0
k_dyn     0.5        180.0      500.0      350.0
k_bs1     0.0        0.0        0.0        0.0
k_bs2     0.0        0.0        0.0        0.0
"""
_mg = dict(C11=59400.0, dC11_dT=0.0, C12=25610.0, dC12_dT=0.0, C13=21440.0,
           dC13_dT=0.0, C33=61600.0, dC33_dT=0.0, C44=16400.0, dC44_dT=0.0,
           G=16400.0, dG_dT=0.0, ca=1.624,
           # tensile twinning
           tau_twin=2.0, drag_twin=10.0, gdot0_twin=1.0e-3, n_twin=20.0,
           gamma_twin=0.1289, f_reorient=0.9, twin_hard=1000.0, twin_hard_exp=10.0,
           temp=300.0, k_B=1.3806503e-20, rho_min=1.0e2, gdot_floor=1.0e-18,
           reorient=0.0)
for _row in _MG_FAMILY.split("\n")[2:-1]:
    _name, *_values = _row.split()
    _mg.update({"%s_%s" % (_name, _f): float(_v)
                for _f, _v in zip(("bas", "pri", "pya", "pyc"), _values)})

# orientation (psi, theta, phi): loading is tension along x
for _case, _euler in (("crystal_mg_dd_a", (0.0, 0.0, 0.0)),       # x || a axis
                      ("crystal_mg_dd_c", (0.0, 90.0, 90.0))):    # x || c axis
    CASES[_case] = dict(
        material="vumat_dd_crystal_plasticity_hcp",
        props=dict(_mg, psi=_euler[0], theta=_euler[1], phi=_euler[2]),
        rho=4.0e1, rho_real=1.74e-9,
        geom=dict(L=1.0, H=1.0, W=1.0, nx=1, ny=1, nz=1),   # unit cube, 1 C3D8
        load=dict(kind="constant_rate", strain_max=0.15,
                  strain_rate=1.0e-3, t_ramp=5.0),
        xi=0.0,
        dt_max=0.004,
        state_output=None)          # material default list

# same tests and properties, implicit (Newton-Raphson) constitutive update
for _c in ("crystal_mg_dd_a", "crystal_mg_dd_c"):
    CASES[_c + "_implicit"] = dict(CASES[_c], material="vumat_dd_crystal_plasticity_hcp_implicit")

case = CASES[CASE]
MATERIAL = case["material"]
PROPS_USER = case["props"]
rho0 = case["rho"]                      # numerical density (mass only)

mat = importlib.import_module(MATERIAL)

unknown = set(PROPS_USER) - set(mat.PROPS_NAMES)
missing = set(mat.PROPS_NAMES) - set(PROPS_USER)
if unknown or missing:
    raise ValueError("%s: unknown props %s, missing props %s"
                     % (MATERIAL, sorted(unknown), sorted(missing)))
props = np.array([PROPS_USER[k] for k in mat.PROPS_NAMES], dtype=float)

# =========================================================
# 1. THREE-DIMENSIONAL MESH
# =========================================================

L = case["geom"]["L"]
H = case["geom"]["H"]
W = case["geom"]["W"]

nx = case["geom"]["nx"]
ny = case["geom"]["ny"]
nz = case["geom"]["nz"]

# Structured brick mesh, Abaqus C3D8 node numbering
xs, ys, zs = (np.linspace(0.0, d, m + 1) for d, m in ((L, nx), (H, ny), (W, nz)))
Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
nid = np.arange(coords.shape[0]).reshape(nz + 1, ny + 1, nx + 1)

corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
           (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]          # (x, y, z)
cells = np.stack([nid[k:nz + k, j:ny + j, i:nx + i].ravel()
                  for i, j, k in corners], axis=1)              # (ncell, 8)

nnode = coords.shape[0]
ndof = 3 * nnode
ncell = cells.shape[0]

# =========================================================
# 2. C3D8 KERNEL (numpy)
#    Standard 8-node trilinear brick, full 2x2x2 Gauss integration.
#    F, sigma and the state live at the 8 Gauss points of every element.
# =========================================================

NGP = 8
npoint = ncell * NGP

# dofs[c, a, i] = global dof of component i at local node a of cell c
dofs = 3 * cells[:, :, None] + np.arange(3)
Xc = coords[cells]                                      # (ncell, 8, 3)

signs = 2.0 * np.array(corners, dtype=float) - 1.0      # parent node coordinates
gauss = signs / np.sqrt(3.0)                            # (8 points, 3), weights 1

# N[g, a] and dN_a/dxi_j at the Gauss points
terms = 1.0 + gauss[:, None, :] * signs[None, :, :]     # [g, a, j]
N = terms.prod(axis=2) / 8.0
dN = np.stack([signs[:, j] * np.delete(terms, j, axis=2).prod(axis=2) / 8.0
               for j in range(3)], axis=2)              # [g, a, j]

Jmap = np.einsum("cai,gaj->cgij", Xc, dN)
detJ = np.linalg.det(Jmap)                              # (ncell, 8)
if np.any(detJ <= 0.0):
    raise RuntimeError("Bad element numbering: non-positive Jacobian")
G = np.einsum("gaj,cgjk->cgak", dN, np.linalg.inv(Jmap))  # dN_a/dX_k
V0 = detJ.ravel()                          # (npoint,) reference volume per Gauss pt
Ve = detJ.sum(axis=1)                      # (ncell,)  element reference volume

I3 = np.eye(3)


def deformation_gradient(u):
    """F = I + grad(u) at the Gauss points, (npoint,3,3)."""
    ue = u[dofs]                                         # [c, a, i]
    return (I3 + np.einsum("cai,cgak->cgik", ue, G)).reshape(npoint, 3, 3)


def element_average(values):
    """Reference-volume average of a Gauss-point scalar, one per element."""
    return (values.reshape(ncell, NGP) * detJ).sum(axis=1) / Ve


def nodal_forces(P):
    """f_a,i = sum_gauss V0 * P_ik dN_a/dX_k  scattered to global dofs."""
    P = P.reshape(ncell, NGP, 3, 3)
    fe = np.einsum("cgik,cgak,cg->cai", P, G, detJ)
    return np.bincount(dofs.ravel(), weights=fe.ravel(), minlength=ndof)


# =========================================================
# 3. MATERIAL POINTS: owns the history, calls the VUMAT
# =========================================================

class MaterialPoints:
    """Holds F, Cauchy stress, state and energy at every integration point."""

    def __init__(self, mat, props, n):
        self.mat, self.props = mat, props
        self.F = np.broadcast_to(I3, (n, 3, 3)).copy()
        self.J = np.ones(n)
        self.sigma = np.zeros((n, 3, 3))
        self.state = mat.initial_state(n, props)
        self.energy = np.zeros(n)

    def update(self, F_new, t, dt):
        """t = time at the END of the increment, dt = its length."""
        J = np.linalg.det(F_new)
        if np.any(J <= 0.0):
            bad = np.flatnonzero(J <= 0.0)
            raise RuntimeError("Element inversion at time %g (%d elements, "
                               "first: %d)" % (t, bad.size, bad[0]))
        sigma, state, energy = self.mat.vumat(
            t, dt, self.props, self.F, F_new,
            self.sigma, self.state, self.energy)
        self.F, self.J = F_new, J
        self.sigma, self.state, self.energy = sigma, state, energy

    def first_piola(self):
        """P = J sigma F^-T, the work-conjugate stress for the force vector."""
        Finv_T = np.swapaxes(np.linalg.inv(self.F), 1, 2)
        return self.J[:, None, None] * (self.sigma @ Finv_T)


mp = MaterialPoints(mat, props, npoint)

# Lumped mass: row-sum, rho0 * int(N_a) dV, same for every component
m_node = rho0 * np.einsum("ga,cg->ca", N, detJ)
w = np.broadcast_to(m_node[:, :, None], dofs.shape)
mass = np.bincount(dofs.ravel(), weights=w.ravel(), minlength=ndof)

if np.any(mass <= 0.0):
    raise RuntimeError("Non-positive lumped mass!")

# =========================================================
# 4. TEST PARAMETERS
# =========================================================

# "uniaxial": symmetry planes x=0, y=0, z=0 + displacement on x=L.
#             Homogeneous uniaxial stress, free lateral contraction,
#             directly comparable with the analytical solution (for
#             orientations that respect the symmetry).
# "clamped" : both ends fully gripped (u=0 left; u=(U,0,0) right).
#             Realistic grips, non-uniform stress near the ends.
GRIP = "uniaxial"

load = case["load"]
strain_max = load["strain_max"]   # final engineering strain
U_max = strain_max * L            # final end displacement

if load["kind"] == "smoothstep":
    # Quintic "smoothstep": U, dU/dt and d2U/dt2 are all zero at t=0 and
    # t=T, so no shock is introduced; peak end velocity 1.875 U_max/T.
    # The strain rate varies along the test: fine for rate-independent
    # materials, NOT what you want for a rate-dependent one.
    T = load["T"]
    v_peak = 1.875 * U_max / T

    def U_of_t(t):
        s = min(max(t / T, 0.0), 1.0)
        return U_max * s**3 * (10.0 - 15.0 * s + 6.0 * s**2)

elif load["kind"] == "constant_rate":
    # Constant nominal strain rate after a smooth ramp-in: the end
    # velocity goes 0 -> v_c along the quintic smoothstep over t_ramp
    # (zero acceleration jump at both ends), then stays at v_c.
    v_c = load["strain_rate"] * L
    t_r = load["t_ramp"]
    T = U_max / v_c + 0.5 * t_r       # the ramp covers v_c*t_r/2 of the stroke
    v_peak = v_c

    def U_of_t(t):
        t = min(max(t, 0.0), T)
        if t < t_r:
            s = t / t_r
            return v_c * t_r * (2.5 * s**4 - 3.0 * s**5 + s**6)
        return v_c * (t - 0.5 * t_r)

else:
    raise ValueError("load kind must be 'smoothstep' or 'constant_rate'")

# Fractional damping on the first axial mode (mass-proportional).
# Keep small: it biases the force by roughly alpha*rho*V_end*L/2.
# 0.0 is allowed; the smooth ramp already excites very little.
xi = case["xi"]

n_frames = 100               # XDMF frames
n_diag = 20                  # diagnostics (energies, reaction) every n_diag steps

# =========================================================
# 5. OUTPUT FIELDS
# =========================================================

stress_comps = [
    ("Cauchy_xx", 0, 0),
    ("Cauchy_yy", 1, 1),
    ("Cauchy_zz", 2, 2),
    ("Cauchy_xy", 0, 1),
    ("Cauchy_yz", 1, 2),
    ("Cauchy_xz", 0, 2),
]

# Which state variables go to XDMF: case override > material default > all.
state_out = (case.get("state_output")
             or getattr(mat, "STATE_OUTPUT", None)
             or mat.STATE_NAMES)
state_out_idx = [mat.STATE_NAMES.index(nm) for nm in state_out]

# dissipated energy, if the material keeps it as a state variable
iWp = mat.STATE_NAMES.index("Wp") if "Wp" in mat.STATE_NAMES else None

# =========================================================
# 6. BOUNDARY CONDITIONS
# =========================================================

left = np.flatnonzero(np.isclose(coords[:, 0], 0.0))
right = np.flatnonzero(np.isclose(coords[:, 0], L))
ymin = np.flatnonzero(np.isclose(coords[:, 1], 0.0))
zmin = np.flatnonzero(np.isclose(coords[:, 2], 0.0))

if GRIP == "uniaxial":
    fixed_dofs = np.concatenate([3 * left, 3 * ymin + 1, 3 * zmin + 2])
elif GRIP == "clamped":
    fixed_dofs = np.concatenate([3 * left, 3 * left + 1, 3 * left + 2,
                                 3 * right + 1, 3 * right + 2])
else:
    raise ValueError("GRIP must be 'uniaxial' or 'clamped'")

# x-dofs on the loaded face: prescribed displacement and reaction force
right_x_dofs = 3 * right

# =========================================================
# 7. TIME DISCRETIZATION
# =========================================================

def probe_max_dilatational_modulus(mat, props, delta=1.0e-6, ndir=2000):
    """
    Largest elastic wave modulus rho*c^2 of the material, found by calling
    the VUMAT itself with tiny increments (the analogue of the Abaqus
    initialisation call): for each direction n and each displacement
    direction a = e_k, F = I + delta a (x) n gives the traction
    t = sigma n = delta * Gamma . a, with Gamma the acoustic tensor
    Gamma_ik = C_ijkl n_j n_l. Its largest eigenvalue over all directions
    is the stiffest (fastest) wave, which is what limits dt. A single
    uniaxial-strain probe along x is not enough for a crystal: the
    modulus along x can be well below the maximum (Cu: 168 GPa along
    <100> vs 238 along <111>).
    Limitation: it sees the INITIAL stiffness (state at t=0, elastic).
    """
    k = np.arange(ndir) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / ndir)
    th = np.pi * (1.0 + 5.0**0.5) * k
    nvec = np.stack([np.cos(th) * np.sin(phi),
                     np.sin(th) * np.sin(phi),
                     np.cos(phi)], axis=1)
    special = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
                        [0, 1, 1], [1, 1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, -1]],
                       dtype=float)
    special /= np.linalg.norm(special, axis=1, keepdims=True)
    nvec = np.vstack([nvec, special])
    nd = nvec.shape[0]

    F = I3 + delta * np.einsum("ki,dj->dkij", I3, nvec)      # [d, k, i, j]
    F = F.reshape(nd * 3, 3, 3)
    npts = nd * 3
    sig, _, _ = mat.vumat(0.0, 1.0, props,
                          np.broadcast_to(I3, (npts, 3, 3)).copy(), F,
                          np.zeros((npts, 3, 3)), mat.initial_state(npts, props),
                          np.zeros(npts))
    sig = sig.reshape(nd, 3, 3, 3)                           # [d, k, i, j]
    trac = np.einsum("dkij,dj->dki", sig, nvec)              # t_i for a = e_k
    Gam = np.swapaxes(trac, 1, 2) / delta                    # [d, i, k]
    Gam = 0.5 * (Gam + np.swapaxes(Gam, 1, 2))
    return np.linalg.eigvalsh(Gam).max()


M_dil = probe_max_dilatational_modulus(mat, props)
c_d = np.sqrt(M_dil / rho0)
h = min(L / nx, H / ny, W / nz)          # shortest element edge

# Stability: 0.2 h/c (vs 0.1 in the vibration case) is still conservative
# for tets with lumped mass; the stretch only makes the material stiffer
# in places, so keep a margin.
# explicit constitutive update has its own limit (case "dt_max", default 0.004 s)
dt = min(0.2 * h / c_d, case.get("dt_max", 0.004))
num_steps = int(np.ceil(T / dt))
dt = T / num_steps
dt2 = dt**2

# Quasi-static check: loading time vs. axial wave transit / first period
t_transit = L / c_d
omega1 = np.pi * c_d / L          # first axial mode, both ends held
alpha = 2.0 * xi * omega1         # Rayleigh mass-proportional coefficient
a_half = 0.5 * alpha * dt

has_ana = (GRIP == "uniaxial") and hasattr(mat, "analytical_uniaxial")

print("--------------------------------------------")
print("3D FINITE-STRAIN EXPLICIT QUASI-STATIC TENSION")
print("--------------------------------------------")
print("Case               :", CASE)
print("Material           :", mat.MATERIAL_NAME)
print("Properties         :", {k: float(v) for k, v in zip(mat.PROPS_NAMES, props)})
print("State variables    :", len(mat.STATE_NAMES), "(written:", list(state_out), ")")
print("Element type       : C3D8 (%d elements, %d nodes, %d Gauss points)"
      % (ncell, nnode, npoint))
print("Grip type          :", GRIP)
print("Density (mass)     :", rho0, " (real %.3g, mass scale x%.3g)"
      % (case["rho_real"], rho0 / case["rho_real"]))
print("Max wave modulus   :", M_dil)
print("Wave speed         :", c_d)
print("Mesh size          :", h)
print("Time step          :", dt)
print("Number of steps    :", num_steps)
print("Load time T        :", T)
print("Nominal strain rate:", U_max / (T - (0.5 * load["t_ramp"] if load["kind"] == "constant_rate" else 0.0)) / L,
      "1/s (average over the full ramp)" if load["kind"] == "smoothstep" else "1/s (constant)")
print("Wave transit L/c   :", t_transit)
print("T / (L/c)          :", T / t_transit, "(want >> 1, ideally > 20)")
print("Peak end speed     :", v_peak, " (should be << c_d =", c_d, ")")
print("Damping alpha      :", alpha)

# =========================================================
# 8. INITIAL CONDITIONS
# =========================================================
# Start at rest in the reference configuration. U(0)=U'(0)=U''(0)=0,
# so a_0 = 0 and u_{-1} = u_0 = 0 is consistent. The material points
# start with F = I, sigma = 0, state = mat.initial_state().

u_nm1 = np.zeros(ndof)
u_n = np.zeros(ndof)

# =========================================================
# 9. OUTPUT
# =========================================================

xdmf_grids = []

out_every = max(1, num_steps // n_frames)


def data_item(values):
    """Array stored as plain text inside the XDMF file (no HDF5 needed)."""
    values = np.asarray(values)
    is_int = values.dtype.kind == "i"
    rows = values.reshape(values.shape[0], -1)
    text = "\n".join(" ".join(("%d" if is_int else "%.12g") % v for v in row)
                     for row in rows)
    return ('<DataItem Dimensions="%s" NumberType="%s" Precision="8" Format="XML">\n'
            '%s\n</DataItem>'
            % (" ".join(map(str, values.shape)), "Int" if is_int else "Float", text))


def attribute(name, values, center):
    return ('<Attribute Name="%s" AttributeType="%s" Center="%s">%s</Attribute>'
            % (name, "Vector" if values.ndim == 2 else "Scalar", center,
               data_item(values)))


def write_frame(t, u):
    """Write displacement, 6 Cauchy components and selected state variables
    at time t (element values = average of the 8 Gauss points). Uses the
    material-point fields from the latest mp.update."""
    atts = [attribute("Displacement", u.reshape(nnode, 3), "Node")]
    for name, i, j in stress_comps:
        atts.append(attribute(name, element_average(mp.sigma[:, i, j]), "Cell"))
    for nm, k in zip(state_out, state_out_idx):
        atts.append(attribute("SDV_" + nm, element_average(mp.state[:, k]), "Cell"))
    xdmf_grids.append(
        '<Grid Name="mesh" GridType="Uniform">'
        '<Topology TopologyType="Hexahedron" NumberOfElements="%d">%s</Topology>'
        '<Geometry GeometryType="XYZ">%s</Geometry><Time Value="%.16g"/>%s</Grid>'
        % (ncell, data_item(cells), data_item(coords), t, "".join(atts)))
    with open("3D_Quasistatic_Tension.xdmf", "w") as f:
        f.write('<?xml version="1.0"?>\n<Xdmf Version="3.0"><Domain>'
                '<Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">\n'
                + "\n".join(xdmf_grids) + "\n</Grid></Domain></Xdmf>\n")


area = H * W
history = []

# =========================================================
# 10. CENTRAL DIFFERENCE LOOP
# =========================================================

for n in range(num_steps):

    t = n * dt

    # ---- constitutive update at t_n (the VUMAT call) ----
    mp.update(deformation_gradient(u_n), t, dt)

    # Internal force (no body force in this test)
    f_int = nodal_forces(mp.first_piola())

    # Acceleration (constrained dofs are overwritten by the BCs below)
    acc = -f_int / mass

    # Central difference with mass-proportional damping:
    # (1 + a dt/2) u_{n+1} = 2 u_n - (1 - a dt/2) u_{n-1} + dt^2 a_n
    u_new = (
        2.0 * u_n - (1.0 - a_half) * u_nm1 + dt2 * acc
    ) / (1.0 + a_half)

    # Prescribed displacement at t_{n+1}
    u_new[fixed_dofs] = 0.0
    u_new[right_x_dofs] = U_of_t((n + 1) * dt)

    # ---------------- diagnostics at t_n ----------------
    if n % n_diag == 0 or n == num_steps - 1:

        vel = (u_new - u_nm1) / (2.0 * dt)
        KE = 0.5 * np.sum(mass * vel**2)
        IE = np.sum(V0 * mp.energy)             # total internal (stored + dissipated)
        Wp = np.sum(V0 * mp.state[:, iWp]) if iWp is not None else 0.0

        R = np.sum(f_int[right_x_dofs])         # reaction force
        Ueng = U_of_t(t)
        lam = 1.0 + Ueng / L
        sig_num = R / area                      # engineering stress (P_xx)
        if has_ana:
            sig_ana, true_ana = mat.analytical_uniaxial(props, lam)
        else:
            sig_ana, true_ana = np.nan, np.nan

        # volume-averaged true stress sigma_xx over the CURRENT volume
        Vcur = V0 * mp.J
        true_num = np.sum(Vcur * mp.sigma[:, 0, 0]) / np.sum(Vcur)

        history.append([t, Ueng, Ueng / L, R, sig_num, sig_ana, KE, IE,
                        true_num, true_ana, Wp])

    if n % out_every == 0:
        write_frame(t, u_n)

    if n % 500 == 0:
        h_ = history[-1]
        print("Step: %6d  t: %.4f  strain: %.4f  KE/IE: %.2e"
              % (n, t, h_[2], h_[6] / max(h_[7], 1e-30)))

    # Rotate time levels
    u_nm1 = u_n
    u_n = u_new

# Final state: one more constitutive evaluation at t = T for the last frame
mp.update(deformation_gradient(u_n), T, dt)
write_frame(T, u_n)

# =========================================================
# 11. POST-PROCESSING
# =========================================================

hist = np.array(history)
np.savetxt(
    "tension_history.csv",
    hist,
    delimiter=",",
    header=("t,U,strain,reaction_force,eng_stress_num,eng_stress_analytical,"
            "KE,IE,cauchy_xx_num,cauchy_xx_analytical,dissipated_energy"),
    comments="",
)

# Quasi-static criterion: KE/IE small once the strain energy is non-trivial
mask = hist[:, 7] > 0.01 * hist[:, 7].max()
ratio = hist[mask, 6] / hist[mask, 7]

# Energy balance: work done by the end load vs internal + kinetic energy.
# The gap is Rayleigh-damping dissipation plus the coarse diagnostic sampling.
Rr, Uu = hist[:, 3], hist[:, 1]
W_ext = np.sum(0.5 * (Rr[1:] + Rr[:-1]) * np.diff(Uu))

print("--------------------------------------------")
print("Max KE/IE (after 1%% of peak IE): %.3e" % ratio.max())
print("   -> quasi-static if below ~1e-2 (ideally 1e-3)")
print("Energy: external work %.4e   internal %.4e   kinetic %.3e   dissipated by plasticity %.4e"
      % (W_ext, hist[-1, 7], hist[-1, 6], hist[-1, 10]))
print("   balance residual (W_ext - IE - KE)/W_ext: %.2e" %
      ((W_ext - hist[-1, 7] - hist[-1, 6]) / W_ext))
if has_ana:
    m = hist[:, 4] > 0.0
    rel = np.abs(hist[m, 4] - hist[m, 5]) / hist[m, 5]
    print("Max rel. error vs analytical P_xx: %.3e" % rel.max())
print("Final strain: %.4f   Final stress: %.4e" % (hist[-1, 2], hist[-1, 4]))
print("History written to tension_history.csv")

# =========================================================
# 12. STRESS-STRAIN CURVE
# =========================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

eps = hist[:, 2]
# stress shown in kPa for the SI case, in the model's own units otherwise
sunit, sfac = ("kPa", 1.0e3) if CASE == "neo_hookean" else ("MPa", 1.0)

# dense analytical curve for the uniaxial case
if has_ana:
    eps_d = np.linspace(0.0, strain_max, 200)
    ana = np.array([mat.analytical_uniaxial(props, 1.0 + e) for e in eps_d])

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

# (a) engineering (nominal) stress: reaction force / initial area
ax[0].plot(eps, hist[:, 4] / sfac, "o", ms=4, mfc="none", label="Simulation")
if has_ana:
    ax[0].plot(eps_d, ana[:, 0] / sfac, "k-", lw=1.2, label="Analytical")
ax[0].set_xlabel("Engineering strain  [-]")
ax[0].set_ylabel(r"Engineering stress  $P_{xx}$  [%s]" % sunit)
ax[0].set_title("Engineering stress-strain")

# (b) true stress: volume-averaged Cauchy sigma_xx
ax[1].plot(eps, hist[:, 8] / sfac, "o", ms=4, mfc="none", label="Simulation")
if has_ana:
    ax[1].plot(eps_d, ana[:, 1] / sfac, "k-", lw=1.2, label="Analytical")
ax[1].set_xlabel("Engineering strain  [-]")
ax[1].set_ylabel(r"Cauchy stress  $\sigma_{xx}$  [%s]" % sunit)
ax[1].set_title("True (Cauchy) stress-strain")

# (c) energy partition: is the run quasi-static, how much is dissipated
ax[2].plot(eps, hist[:, 7], "-", label="Internal (total)")
ax[2].plot(eps, hist[:, 10], "--", label="Dissipated (plasticity)")
ax[2].plot(eps, hist[:, 6], ":", label="Kinetic")
ax[2].set_xlabel("Engineering strain  [-]")
ax[2].set_ylabel("Energy  [model units]")
ax[2].set_title("Energy partition")

for a in ax:
    a.grid(alpha=0.3)
    a.legend()

fig.tight_layout()
fig.savefig("stress_strain.png", dpi=200)
plt.close(fig)

print("Stress-strain plot written to stress_strain.png")
print("3D simulation completed.")
