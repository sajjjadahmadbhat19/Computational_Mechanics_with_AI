"""
explicit_solver.py  -  general finite-strain explicit dynamics FE solver (NumPy only)

Total Lagrangian, central difference, row-sum lumped mass.
Nothing in this file knows about any particular problem: a problem file builds
a mesh, sections, boundary conditions and loads, then calls solve().

    nodes  : (nnode, 3) reference coordinates
    cells  : (ncell, nodes per element) connectivity, 0-based, Abaqus order
    Section: material module + properties + density on a set of cells
    BC     : prescribed displacement component on a set of nodes
    Load   : total force on a set of nodes, shared equally between them
             (not a consistent surface traction on a non-uniform face)

Material contract (a module):
    MATERIAL_NAME, PROPS_NAMES, STATE_NAMES, optional STATE_OUTPUT
    initial_state(n, props) -> (n, nstate)
    vumat(t, dt, props, F_old, F_new, stress_old, state_old, energy_old)
        -> (cauchy, state_new, energy_new)

New element types: write a class like C3D8 and pass it to Model(element=...).
Serial. One element type per model.
"""

import numpy as np

I3 = np.eye(3)


# =====================================================================
# amplitudes: callables t -> value
# =====================================================================
def smoothstep(final, T):
    """Quintic ramp 0 -> final over [0, T]; zero velocity/acceleration at ends."""
    def amp(t):
        s = min(max(t / T, 0.0), 1.0)
        return final * s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    return amp


def constant_rate(rate, t_ramp, t_end):
    """Velocity 0 -> rate along a quintic smoothstep over t_ramp, then constant."""
    def amp(t):
        t = min(max(t, 0.0), t_end)
        if t < t_ramp:
            s = t / t_ramp
            return rate * t_ramp * (2.5 * s**4 - 3.0 * s**5 + s**6)
        return rate * (t - 0.5 * t_ramp)
    return amp


# =====================================================================
# element
# =====================================================================
class C3D8:
    """8-node trilinear brick, full 2x2x2 Gauss integration."""

    NNODE = 8
    NGP = 8
    XDMF_TYPE = "Hexahedron"
    CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]

    def __init__(self):
        signs = 2.0 * np.array(self.CORNERS, dtype=float) - 1.0
        gauss = signs / np.sqrt(3.0)                      # weights are 1
        terms = 1.0 + gauss[:, None, :] * signs[None, :, :]
        self.N = terms.prod(axis=2) / 8.0                 # [g, a]
        self.dN = np.stack(
            [signs[:, j] * np.delete(terms, j, axis=2).prod(axis=2) / 8.0
             for j in range(3)], axis=2)                  # [g, a, j]

    def geometry(self, Xc):
        """Xc (ncell,8,3) -> dN/dX (ncell,ngp,8,3), dV (ncell,ngp),
        characteristic length per cell (volume / largest face area)."""
        Jmap = np.einsum("cai,gaj->cgij", Xc, self.dN)
        detJ = np.linalg.det(Jmap)
        if np.any(detJ <= 0.0):
            raise RuntimeError("Bad element numbering: non-positive Jacobian")
        G = np.einsum("gaj,cgjk->cgak", self.dN, np.linalg.inv(Jmap))
        area = np.stack(
            [0.5 * np.linalg.norm(np.cross(Xc[:, c] - Xc[:, a],
                                           Xc[:, d] - Xc[:, b]), axis=1)
             for a, b, c, d in self.FACES], axis=1)
        return G, detJ, detJ.sum(axis=1) / area.max(axis=1)


# =====================================================================
# mesh helper
# =====================================================================
def box_mesh(L, H, W, nx, ny, nz):
    """Structured C3D8 box. Returns (nodes, cells)."""
    xs, ys, zs = (np.linspace(0.0, d, m + 1)
                  for d, m in ((L, nx), (H, ny), (W, nz)))
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    nodes = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    nid = np.arange(nodes.shape[0]).reshape(nz + 1, ny + 1, nx + 1)
    cells = np.stack([nid[k:nz + k, j:ny + j, i:nx + i].ravel()
                      for i, j, k in C3D8.CORNERS], axis=1)
    return nodes, cells


def nodes_on(nodes, axis, value):
    """Node numbers on the plane x[axis] = value."""
    return np.flatnonzero(np.isclose(nodes[:, axis], value))


# =====================================================================
# model definition
# =====================================================================
class Section:
    """
    material   : module following the contract above
    props      : dict, keys = material.PROPS_NAMES
    density    : density used for the lumped mass (may be mass-scaled)
    cells      : cell numbers (None = all cells)
    init_state : optional f(state, cell_of_point) that edits the initial state
                 in place, e.g. one crystal orientation per grain
    """

    def __init__(self, material, props, density, cells=None, init_state=None):
        unknown = set(props) - set(material.PROPS_NAMES)
        missing = set(material.PROPS_NAMES) - set(props)
        if unknown or missing:
            raise ValueError("%s: unknown props %s, missing props %s"
                             % (material.__name__, sorted(unknown), sorted(missing)))
        self.material = material
        self.props = np.array([props[k] for k in material.PROPS_NAMES], dtype=float)
        self.density = density
        self.cells = cells
        self.init_state = init_state


class BC:
    """u[component] = amplitude(t) on the nodes; amplitude None means fixed."""

    def __init__(self, nodes, component, amplitude=None, name=None):
        self.nodes = np.asarray(nodes, dtype=int)
        self.component = component
        self.amplitude = amplitude
        self.name = name

    def value(self, t):
        return 0.0 if self.amplitude is None else self.amplitude(t)


class Load:
    """Total force amplitude(t) in one component, shared by the nodes."""

    def __init__(self, nodes, component, amplitude):
        self.nodes = np.asarray(nodes, dtype=int)
        self.component = component
        self.amplitude = amplitude


class _Points:
    """History of the material points of one section."""

    def __init__(self, section, cells, ngp):
        self.section = section
        self.idx = (cells[:, None] * ngp + np.arange(ngp)).ravel()
        n = self.idx.size
        mat = section.material
        self.F = np.broadcast_to(I3, (n, 3, 3)).copy()
        self.sigma = np.zeros((n, 3, 3))
        self.state = mat.initial_state(n, section.props)
        if section.init_state is not None:
            section.init_state(self.state, np.repeat(cells, ngp))
        self.energy = np.zeros(n)

    def update(self, F_new, t, dt):
        self.sigma, self.state, self.energy = self.section.material.vumat(
            t, dt, self.section.props, self.F, F_new,
            self.sigma, self.state, self.energy)
        self.F = F_new

    def state_var(self, name):
        names = self.section.material.STATE_NAMES
        return self.state[:, names.index(name)] if name in names else None


class Model:
    def __init__(self, nodes, cells, sections, bcs=(), loads=(),
                 body_acceleration=None, initial_velocity=None, element=None):
        self.element = element if element is not None else C3D8()
        self.nodes = np.asarray(nodes, dtype=float)
        self.cells = np.asarray(cells, dtype=int)
        self.nnode = len(self.nodes)
        self.ncell = len(self.cells)
        self.ndof = 3 * self.nnode
        self.ngp = self.element.NGP
        self.npoint = self.ncell * self.ngp
        self.bcs, self.loads = list(bcs), list(loads)

        self.dofs = 3 * self.cells[:, :, None] + np.arange(3)
        self.G, self.dV, self.h = self.element.geometry(self.nodes[self.cells])
        self.V0 = self.dV.ravel()
        self.Ve = self.dV.sum(axis=1)

        # sections -> material points
        owner = np.zeros(self.ncell, dtype=int)
        self.points = []
        rho = np.zeros(self.ncell)
        for sec in sections:
            c = (np.arange(self.ncell) if sec.cells is None
                 else np.asarray(sec.cells, dtype=int))
            np.add.at(owner, c, 1)
            rho[c] = sec.density
            self.points.append(_Points(sec, c, self.ngp))
        if np.any(owner != 1):
            raise ValueError("every cell needs exactly one section")

        # lumped mass
        m_node = rho[:, None] * np.einsum("ga,cg->ca", self.element.N, self.dV)
        w = np.broadcast_to(m_node[:, :, None], self.dofs.shape)
        self.mass = np.bincount(self.dofs.ravel(), weights=w.ravel(),
                                minlength=self.ndof)
        if np.any(self.mass <= 0.0):
            raise RuntimeError("Non-positive lumped mass (unused node?)")

        # boundary conditions
        self.bc_dofs = [3 * b.nodes + b.component for b in self.bcs]
        count = np.zeros(self.ndof, dtype=int)
        driven = np.zeros(self.ndof, dtype=bool)
        for b, d in zip(self.bcs, self.bc_dofs):
            if d.size == 0:
                raise ValueError("BC %r has no nodes" % b.name)
            count[d] += 1
            driven[d] |= b.amplitude is not None
        if np.any(driven & (count > 1)):
            raise ValueError("a driven dof is also in another BC")
        self.constrained = count > 0

        self.body_force = np.zeros(self.ndof)
        if body_acceleration is not None:
            self.body_force = self.mass * np.tile(body_acceleration, self.nnode)
        self.v0 = (np.zeros(self.ndof) if initial_velocity is None else
                   np.asarray(initial_velocity, dtype=float).reshape(self.ndof).copy())

        # output fields and the stiffest wave
        self.output_names = []
        for p in self.points:
            m = p.section.material
            for nm in getattr(m, "STATE_OUTPUT", None) or m.STATE_NAMES:
                if nm not in self.output_names:
                    self.output_names.append(nm)
        self.wave_speed = np.zeros(self.ncell)
        for p in self.points:
            M = max_wave_modulus(p.section.material, p.section.props)
            self.wave_speed[p.idx[::self.ngp] // self.ngp] = np.sqrt(M / p.section.density)

    # ---- kinematics / assembly ----------------------------------------
    def deformation_gradient(self, u):
        F = I3 + np.einsum("cai,cgak->cgik", u[self.dofs], self.G)
        return F.reshape(self.npoint, 3, 3)

    def update_materials(self, u, t, dt):
        """Constitutive update; returns internal nodal forces."""
        F = self.deformation_gradient(u)
        J = np.linalg.det(F)
        if np.any(J <= 0.0):
            bad = np.flatnonzero(J <= 0.0)
            raise RuntimeError("Element inversion at time %g (%d points, first "
                               "in element %d)" % (t, bad.size, bad[0] // self.ngp))
        sigma = np.empty((self.npoint, 3, 3))
        for p in self.points:
            p.update(F[p.idx], t, dt)
            sigma[p.idx] = p.sigma
        self.J, self.sigma = J, sigma
        Finv_T = np.swapaxes(np.linalg.inv(F), 1, 2)
        P = (J[:, None, None] * (sigma @ Finv_T)).reshape(self.ncell, self.ngp, 3, 3)
        fe = np.einsum("cgik,cgak,cg->cai", P, self.G, self.dV)
        return np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=self.ndof)

    def external_force(self, t):
        f = self.body_force.copy()
        for ld in self.loads:
            np.add.at(f, 3 * ld.nodes + ld.component,
                      ld.amplitude(t) / ld.nodes.size)
        return f

    # ---- field helpers ------------------------------------------------
    def point_state(self, name):
        """State variable at all points (0 where a material lacks it)."""
        out = np.zeros(self.npoint)
        for p in self.points:
            v = p.state_var(name)
            if v is not None:
                out[p.idx] = v
        return out

    def element_average(self, values):
        v = values.reshape(self.ncell, self.ngp)
        return (v * self.dV).sum(axis=1) / self.Ve


def max_wave_modulus(mat, props, delta=1.0e-6, ndir=2000):
    """
    Largest rho*c^2 of the INITIAL material, probed through the VUMAT: apply
    F = I + delta a (x) n and take the largest eigenvalue of the acoustic
    tensor over many directions n.
    """
    k = np.arange(ndir) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / ndir)
    th = np.pi * (1.0 + 5.0**0.5) * k
    nvec = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi),
                     np.cos(phi)], axis=1)
    special = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
                        [0, 1, 1], [1, 1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, -1]],
                       dtype=float)
    special /= np.linalg.norm(special, axis=1, keepdims=True)
    nvec = np.vstack([nvec, special])
    nd = nvec.shape[0]
    npts = nd * 3
    F = (I3 + delta * np.einsum("ki,dj->dkij", I3, nvec)).reshape(npts, 3, 3)
    sig, _, _ = mat.vumat(0.0, 1.0, props,
                          np.broadcast_to(I3, (npts, 3, 3)).copy(), F,
                          np.zeros((npts, 3, 3)), mat.initial_state(npts, props),
                          np.zeros(npts))
    sig = sig.reshape(nd, 3, 3, 3)
    Gam = np.swapaxes(np.einsum("dkij,dj->dki", sig, nvec), 1, 2) / delta
    Gam = 0.5 * (Gam + np.swapaxes(Gam, 1, 2))
    return np.linalg.eigvalsh(Gam).max()


# =====================================================================
# XDMF output (plain text, file stays valid after every frame)
# =====================================================================
class XDMFWriter:
    FOOTER = "</Grid></Domain></Xdmf>\n"

    def __init__(self, path, model):
        self.model = model
        self.f = open(path, "w")
        self.f.write('<?xml version="1.0"?>\n<Xdmf Version="3.0"><Domain>'
                     '<Grid Name="TimeSeries" GridType="Collection" '
                     'CollectionType="Temporal">\n')
        self.end = self.f.tell()

    @staticmethod
    def _data(values):
        values = np.asarray(values)
        is_int = values.dtype.kind == "i"
        rows = values.reshape(values.shape[0], -1)
        text = "\n".join(" ".join(("%d" if is_int else "%.12g") % v for v in row)
                         for row in rows)
        return ('<DataItem Dimensions="%s" NumberType="%s" Precision="8" Format="XML">\n'
                '%s\n</DataItem>'
                % (" ".join(map(str, values.shape)), "Int" if is_int else "Float", text))

    def _attr(self, name, values, center):
        return ('<Attribute Name="%s" AttributeType="%s" Center="%s">%s</Attribute>'
                % (name, "Vector" if values.ndim == 2 else "Scalar", center,
                   self._data(values)))

    def write(self, t, u):
        m = self.model
        atts = [self._attr("Displacement", u.reshape(m.nnode, 3), "Node")]
        for name, i, j in (("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2),
                           ("xy", 0, 1), ("yz", 1, 2), ("xz", 0, 2)):
            atts.append(self._attr("Cauchy_" + name,
                                   m.element_average(m.sigma[:, i, j]), "Cell"))
        for nm in m.output_names:
            atts.append(self._attr("SDV_" + nm,
                                   m.element_average(m.point_state(nm)), "Cell"))
        self.f.seek(self.end)
        self.f.write(
            '<Grid Name="mesh" GridType="Uniform">'
            '<Topology TopologyType="%s" NumberOfElements="%d">%s</Topology>'
            '<Geometry GeometryType="XYZ">%s</Geometry><Time Value="%.16g"/>%s</Grid>\n'
            % (m.element.XDMF_TYPE, m.ncell, self._data(m.cells),
               self._data(m.nodes), t, "".join(atts)))
        self.end = self.f.tell()
        self.f.write(self.FOOTER)
        self.f.truncate()
        self.f.flush()

    def close(self):
        self.f.close()


# =====================================================================
# solver
# =====================================================================
def time_step(model, T, safety=0.2, dt_max=None):
    """Return (dt, number of steps) so that the steps end exactly at T."""
    dt = safety * np.min(model.h / model.wave_speed)
    if dt_max is not None:
        dt = min(dt, dt_max)
    n = int(np.ceil(T / dt))
    return T / n, n


def solve(model, T, safety=0.2, dt_max=None, alpha=0.0, xdmf=None,
          n_frames=100, n_diag=20, print_every=500):
    """
    Central-difference integration from 0 to T. Runs once per Model (the
    material points keep their history).
    alpha : mass-proportional Rayleigh damping coefficient [1/time]
    Returns a list of dicts sampled every n_diag steps:
        t, KE, IE, Wp, W_ext, cauchy (3x3 volume average),
        reaction {bc name: summed force}, displacement {bc name: value}
    Reactions are internal minus external force at the constrained dofs.
    """
    dt, nsteps = time_step(model, T, safety, dt_max)
    a_half = 0.5 * alpha * dt
    dt2 = dt**2
    out_every = max(1, nsteps // n_frames)
    fixed = model.constrained
    mass = model.mass

    u_n = np.zeros(model.ndof)
    for b, d in zip(model.bcs, model.bc_dofs):
        u_n[d] = b.value(0.0)
    v0 = model.v0.copy()
    v0[fixed] = 0.0
    f0 = model.external_force(0.0) - model.update_materials(u_n, 0.0, 0.0)
    a0 = np.where(fixed, 0.0, f0 / mass - alpha * v0)
    u_nm1 = u_n - dt * v0 + 0.5 * dt2 * a0

    writer = XDMFWriter(xdmf, model) if xdmf else None
    history = []
    W_ext, Q_prev, u_prev = 0.0, None, None

    for n in range(nsteps):
        t = n * dt

        f_int = model.update_materials(u_n, t, dt)
        f_ext = model.external_force(t)

        acc = (f_ext - f_int) / mass
        u_new = (2.0 * u_n - (1.0 - a_half) * u_nm1 + dt2 * acc) / (1.0 + a_half)
        for b, d in zip(model.bcs, model.bc_dofs):
            u_new[d] = b.value((n + 1) * dt)

        # work of the applied loads and of the supports
        Q = np.where(fixed, f_int, f_ext)
        if Q_prev is not None:
            W_ext += 0.5 * np.dot(Q + Q_prev, u_n - u_prev)
        Q_prev, u_prev = Q, u_n

        if n % n_diag == 0 or n == nsteps - 1:
            vel = (u_new - u_nm1) / (2.0 * dt)
            Vcur = model.V0 * model.J
            R = f_int - f_ext
            named = [(b, d) for b, d in zip(model.bcs, model.bc_dofs) if b.name]
            history.append(dict(
                t=t,
                KE=0.5 * np.sum(mass * vel**2),
                IE=sum(np.sum(model.V0[p.idx] * p.energy) for p in model.points),
                Wp=np.sum(model.V0 * model.point_state("Wp")),
                W_ext=W_ext,
                cauchy=np.einsum("c,cij->ij", Vcur, model.sigma) / np.sum(Vcur),
                reaction={b.name: np.sum(R[d]) for b, d in named},
                displacement={b.name: b.value(t) for b, d in named}))

        if writer and n % out_every == 0:
            writer.write(t, u_n)

        if print_every and n % print_every == 0:
            h = history[-1]
            print("Step: %7d / %d  t: %.4f  KE/IE: %.2e"
                  % (n, nsteps, t, h["KE"] / max(h["IE"], 1e-30)))

        u_nm1, u_n = u_n, u_new

    # last constitutive evaluation at t = T, for the last frame
    model.update_materials(u_n, T, dt)
    if writer:
        writer.write(T, u_n)
        writer.close()
    return history
