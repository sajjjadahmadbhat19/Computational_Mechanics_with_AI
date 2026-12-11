import importlib

import numpy as np

# =========================================================
# GOSS SINGLE-CRYSTAL COMPRESSION, EXPLICIT DYNAMICS
# Same BVP as the Abaqus job WEDGE2_110_THAT250VUMAT.inp:
# cylinder (R = 6.35, height 12.7, axis y), 40 C3D6 wedges.
# Mesh and node sets are read from the .inp. Units: mm, N, s, MPa.
# DRIVER ONLY. Material by MODEL below:
#   "dd"               vumat_dd_crystal_plasticity.py  (dislocation density)
#   "phenomenological" vumat_crystal_plasticity.py     (Kalidindi et al.)
# =========================================================

INP = "WEDGE2_110_THAT250VUMAT.inp"
MODEL = "dd"            # "dd" | "phenomenological"

# Elastic constants and Euler angles, shared by both models (from the .inp).
# CHECK psi, theta, phi: the .inp has 0,0,0, which in the usual convention is
# <100> along the load axis, not Goss. See the modulus check printed at start.
ELASTIC = dict(C11=170000.0, C12=124000.0, C44=75000.0,
               psi=0.0, theta=45.0, phi=0.0)

MODELS = {
    "dd": ("vumat_dd_crystal_plasticity", dict(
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
        h_lat=0.0)),
    # *User Material constants 7-14 of the .inp (15-18 are all zero there)
    "phenomenological": ("vumat_crystal_plasticity", dict(
        g0=1.0e-3, am=0.012, s0=16.0,
        h0=250.0, s_sat=190.0, ah=2.5, A00=1.0, A01=1.4)),
}
MATERIAL, FLOW = MODELS[MODEL]
PROPS_USER = {**ELASTIC, **FLOW}

VELOCITY = 0.008        # top-face speed in -y (BC-3)
STEP_TIME = 1000.0      # *Dynamic, Explicit step time
T_RAMP = 5.0            # smooth ramp-in (Abaqus applies the velocity abruptly)
# Numerical density for mass only (the real one, 8.908e-9, would need ~1e10
# steps). With the DD model on this mesh, stress in the early (yield) region:
#   RHO = 200   up to 7% off          RHO = 100   within 2%, dt = DT_CAP
#   RHO = 10    within 0.2% of RHO = 2, but about 3x as many steps
RHO = 100.0
DT_CAP = 0.004          # limit for the explicit slip/density update
STATE_OUTPUT_WANTED = ("PEEQ", "Wp", "rhom_total", "rhoi_total")

mat = importlib.import_module(MATERIAL)
unknown = set(PROPS_USER) - set(mat.PROPS_NAMES)
missing = set(mat.PROPS_NAMES) - set(PROPS_USER)
if unknown or missing:
    raise ValueError("%s: unknown props %s, missing props %s"
                     % (MATERIAL, sorted(unknown), sorted(missing)))
props = np.array([PROPS_USER[k] for k in mat.PROPS_NAMES], dtype=float)

# =========================================================
# 1. MESH AND NODE SETS FROM THE ABAQUS INPUT FILE
# =========================================================

def read_inp(path):
    nodes, elems, nsets = {}, [], {}
    mode, name, gen = None, None, False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                parts = [p.strip() for p in line.split(",")]
                key = parts[0].lower()
                opts = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
                mode = key if key in ("*node", "*element", "*nset") else None
                if key == "*element" and opts.get("type") != "C3D6":
                    raise ValueError("only C3D6 is supported")
                if key == "*nset":
                    name = opts["nset"]
                    gen = "generate" in [p.lower() for p in parts]
                    nsets[name] = []
                continue
            vals = [v for v in line.split(",") if v.strip()]
            if mode == "*node":
                nodes[int(vals[0])] = [float(v) for v in vals[1:4]]
            elif mode == "*element":
                elems.append([int(v) for v in vals[1:7]])
            elif mode == "*nset":
                if gen:
                    a, b, s = (int(v) for v in vals)
                    nsets[name] += range(a, b + 1, s)
                else:
                    nsets[name] += [int(v) for v in vals]
    labels = sorted(nodes)
    index = {n: i for i, n in enumerate(labels)}
    coords = np.array([nodes[n] for n in labels])
    cells = np.array([[index[n] for n in e] for e in elems])
    nsets = {k: np.array([index[n] for n in v]) for k, v in nsets.items()}
    return coords, cells, nsets

coords, cells, nsets = read_inp(INP)
bottom, centre, top = nsets["Set-6"], nsets["Set-7"], nsets["Set-8"]
nnode, ncell = coords.shape[0], cells.shape[0]
ndof = 3 * nnode

# =========================================================
# 2. C3D6 KERNEL: full integration, 3 triangle x 2 axial points
# =========================================================

NGP = 6
npoint = ncell * NGP
dofs = 3 * cells[:, :, None] + np.arange(3)
Xc = coords[cells]

tri = [(1/6, 1/6), (2/3, 1/6), (1/6, 2/3)]
N = np.zeros((NGP, 6))
dN = np.zeros((NGP, 6, 3))
weight = np.full(NGP, 1.0 / 6.0)
g = 0
for z in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
    for r, s in tri:
        L3 = np.array([1.0 - r - s, r, s])
        dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        for face, sg in ((0, -1.0), (1, 1.0)):
            a = slice(3 * face, 3 * face + 3)
            N[g, a] = L3 * (1.0 + sg * z) / 2.0
            dN[g, a, :2] = dL * (1.0 + sg * z) / 2.0
            dN[g, a, 2] = L3 * sg / 2.0
        g += 1

Jmap = np.einsum("cai,gaj->cgij", Xc, dN)
detJ = np.linalg.det(Jmap)
if np.any(detJ <= 0.0):
    raise RuntimeError("Bad element numbering: non-positive Jacobian")
G = np.einsum("gaj,cgjk->cgak", dN, np.linalg.inv(Jmap))
dV = detJ * weight                          # (ncell, NGP)
V0 = dV.ravel()
Ve = dV.sum(axis=1)

I3 = np.eye(3)


def deformation_gradient(u):
    ue = u[dofs]
    return (I3 + np.einsum("cai,cgak->cgik", ue, G)).reshape(npoint, 3, 3)


def element_average(values):
    return (values.reshape(ncell, NGP) * dV).sum(axis=1) / Ve


def nodal_forces(P):
    P = P.reshape(ncell, NGP, 3, 3)
    fe = np.einsum("cgik,cgak,cg->cai", P, G, dV)
    return np.bincount(dofs.ravel(), weights=fe.ravel(), minlength=ndof)


# =========================================================
# 3. MATERIAL POINTS (unchanged from the tension driver)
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

m_node = RHO * np.einsum("ga,cg->ca", N, dV)
mass = np.bincount(dofs.ravel(),
                   weights=np.broadcast_to(m_node[:, :, None], dofs.shape).ravel(),
                   minlength=ndof)

# =========================================================
# 4. LOADING AND BOUNDARY CONDITIONS (as in the .inp)
# =========================================================

height = coords[:, 1].max() - coords[:, 1].min()
area = V0.sum() / height                    # initial cross-section of the mesh
U_max = VELOCITY * STEP_TIME                # total shortening
T = STEP_TIME + 0.5 * T_RAMP                # ramp-in, same final shortening


def U_of_t(t):
    """Axial displacement of the top face (negative = compression)."""
    t = min(max(t, 0.0), T)
    if t < T_RAMP:
        s = t / T_RAMP
        return -VELOCITY * T_RAMP * (2.5 * s**4 - 3.0 * s**5 + s**6)
    return -VELOCITY * (t - 0.5 * T_RAMP)


# BC-1: bottom face u_y = 0.  BC-2: bottom centre node u_x = u_z = 0.
# Everything else is free (frictionless platens). As in the .inp, rigid
# rotation about y is not restrained.
fixed_dofs = np.concatenate([3 * bottom + 1, 3 * centre, 3 * centre + 2])
top_y_dofs = 3 * top + 1                    # BC-3

# =========================================================
# 5. TIME STEP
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
c_d = np.sqrt(M_dil / RHO)

# smallest dimension: triangle altitude or element height
tri_x = Xc[:, :3]
e = np.stack([tri_x[:, 1] - tri_x[:, 0], tri_x[:, 2] - tri_x[:, 1],
              tri_x[:, 0] - tri_x[:, 2]], axis=1)
twoA = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1)
h = min((twoA / np.linalg.norm(e, axis=2).max(axis=1)).min(),
        np.linalg.norm(Xc[:, 3:] - Xc[:, :3], axis=2).min())

dt = min(0.2 * h / c_d, DT_CAP)
num_steps = int(np.ceil(T / dt))
dt = T / num_steps


def elastic_moduli_xyz(delta=1.0e-6):
    """Young's moduli along global x, y, z, probed from the VUMAT.
    Tells which crystal direction the orientation puts on each axis."""
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    F = np.tile(I3, (6, 1, 1))
    for k, (i, j) in enumerate(pairs):
        F[k, i, j] += 0.5 * delta if i != j else delta
        if i != j:
            F[k, j, i] += 0.5 * delta
    sig, _, _ = mat.vumat(0.0, 1.0, props, np.tile(I3, (6, 1, 1)), F,
                          np.zeros((6, 3, 3)), mat.initial_state(6, props),
                          np.zeros(6))
    C = np.array([[sig[k, i, j] for k in range(6)] for i, j in pairs]) / delta
    return 1.0 / np.diag(np.linalg.inv(C))[:3]


C11, C12, C44 = PROPS_USER["C11"], PROPS_USER["C12"], PROPS_USER["C44"]
S11 = (C11 + C12) / ((C11 - C12) * (C11 + 2 * C12))
S12 = -C12 / ((C11 - C12) * (C11 + 2 * C12))
aniso = S11 - S12 - 0.5 / C44
E100, E110, E111 = (1.0 / (S11 - 2 * aniso * f) for f in (0.0, 0.25, 1.0 / 3.0))
E_xyz = elastic_moduli_xyz()

print("--------------------------------------------")
print("GOSS COMPRESSION, C3D6 (%d elements, %d nodes, %d points)" % (ncell, nnode, npoint))
print("Material           :", mat.MATERIAL_NAME)
print("Properties         :", {k: float(v) for k, v in zip(mat.PROPS_NAMES, props)})
print("Height / area      : %.4f / %.4f" % (height, area))
print("Time step, steps   : %.5g, %d" % (dt, num_steps))
print("Final shortening   : %.4f  (eng. strain %.4f, true strain %.4f)"
      % (U_max, -U_max / height, np.log(1 - U_max / height)))
print("--- orientation check (initial Young's modulus, MPa) ---")
print("  along x, y(load), z : %.0f  %.0f  %.0f" % tuple(E_xyz))
print("  cubic reference     : <100> %.0f  <110> %.0f  <111> %.0f" % (E100, E110, E111))
if abs(E_xyz[1] - E110) > 0.02 * E110:
    print("  WARNING: the load axis y is NOT a <110> direction. Not a Goss test.")
print("--------------------------------------------")

iWp = mat.STATE_NAMES.index("Wp") if "Wp" in mat.STATE_NAMES else None
state_out = [s for s in STATE_OUTPUT_WANTED if s in mat.STATE_NAMES]
stress_comps = [("Cauchy_xx", 0, 0), ("Cauchy_yy", 1, 1), ("Cauchy_zz", 2, 2),
                ("Cauchy_xy", 0, 1), ("Cauchy_yz", 1, 2), ("Cauchy_xz", 0, 2)]
xdmf_grids = []
out_every = max(1, num_steps // 100)
n_diag = 20
vtk_cells = cells[:, [0, 2, 1, 3, 5, 4]]    # XDMF/VTK wedge node order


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
    atts = [attribute("Displacement", u.reshape(nnode, 3), "Node")]
    for name, i, j in stress_comps:
        atts.append(attribute(name, element_average(mp.sigma[:, i, j]), "Cell"))
    for nm in state_out:
        atts.append(attribute("SDV_" + nm, element_average(
            mp.state[:, mat.STATE_NAMES.index(nm)]), "Cell"))
    xdmf_grids.append(
        '<Grid Name="mesh" GridType="Uniform">'
        '<Topology TopologyType="Wedge" NumberOfElements="%d">%s</Topology>'
        '<Geometry GeometryType="XYZ">%s</Geometry><Time Value="%.16g"/>%s</Grid>'
        % (ncell, data_item(vtk_cells), data_item(coords), t, "".join(atts)))
    with open("Goss_Compression_%s.xdmf" % MODEL, "w") as f:
        f.write('<?xml version="1.0"?>\n<Xdmf Version="3.0"><Domain>'
                '<Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">\n'
                + "\n".join(xdmf_grids) + "\n</Grid></Domain></Xdmf>\n")


# =========================================================
# 6. CENTRAL DIFFERENCE LOOP
# =========================================================

u_nm1 = np.zeros(ndof)
u_n = np.zeros(ndof)
history = []


def record(t, u, vel, f_int):
    KE = 0.5 * np.sum(mass * vel**2)
    IE = np.sum(V0 * mp.energy)
    Wp = np.sum(V0 * mp.state[:, iWp]) if iWp is not None else 0.0
    R = np.sum(f_int[top_y_dofs])
    eng = U_of_t(t) / height
    Vcur = V0 * mp.J
    syy = mp.sigma[:, 1, 1]
    true_num = np.sum(Vcur * syy) / Vcur.sum()
    Fm = np.einsum("p,pij->ij", V0, mp.F) / V0.sum()
    history.append([t, eng, np.log(1.0 + eng), R, R / area, true_num,
                    np.log(Fm[0, 0]), np.log(Fm[2, 2]), np.ptp(syy), KE, IE, Wp])


for n in range(num_steps):
    t = n * dt
    mp.update(deformation_gradient(u_n), t, dt)
    f_int = nodal_forces(mp.first_piola())
    u_new = 2.0 * u_n - u_nm1 - dt**2 * f_int / mass
    u_new[fixed_dofs] = 0.0
    u_new[top_y_dofs] = U_of_t((n + 1) * dt)

    if n % n_diag == 0:
        record(t, u_n, (u_new - u_nm1) / (2.0 * dt), f_int)
    if n % out_every == 0:
        write_frame(t, u_n)
    if n % 5000 == 0:
        r = history[-1]
        print("Step %7d / %d  true strain %.4f  true stress %.3f  KE/IE %.2e"
              % (n, num_steps, r[2], r[5], r[9] / max(r[10], 1e-30)), flush=True)

    u_nm1, u_n = u_n, u_new

# final state at t = T
mp.update(deformation_gradient(u_n), T, dt)
record(T, u_n, (u_n - u_nm1) / dt, nodal_forces(mp.first_piola()))
write_frame(T, u_n)

# =========================================================
# 7. POST-PROCESSING (compression is negative in the CSV)
# =========================================================

hist = np.array(history)
np.savetxt("goss_history_%s.csv" % MODEL, hist, delimiter=",", comments="",
           header="t,eng_strain,true_strain,reaction_force,eng_stress,cauchy_yy,"
                  "true_strain_x,true_strain_z,cauchy_yy_spread,KE,IE,dissipated_energy")

mask = hist[:, 10] > 0.01 * hist[:, 10].max()
print("Max KE/IE (after 1%% of peak IE): %.3e" % (hist[mask, 9] / hist[mask, 10]).max())
print("Max spread of Cauchy_yy over all points: %.3e MPa (0 = homogeneous)" % hist[:, 8].max())
print("Final true strain %.4f, true stress %.4f, lateral true strains x %.4f z %.4f"
      % (hist[-1, 2], hist[-1, 5], hist[-1, 6], hist[-1, 7]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(-hist[:, 2], -hist[:, 5], lw=1.5)
ax.set_xlabel("Compressive true strain |ln(h/h0)|")
ax.set_ylabel(r"Compressive true stress $-\sigma_{yy}$ [MPa]")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("goss_stress_strain_%s.png" % MODEL, dpi=200)
print("Written: goss_history_%s.csv, goss_stress_strain_%s.png, "
      "Goss_Compression_%s.xdmf" % (MODEL, MODEL, MODEL))
