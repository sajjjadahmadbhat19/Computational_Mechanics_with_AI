"""Incremental Newton solver with automatic step cutting. No need to edit."""
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from element import element
from material import MaterialError

def ramp(t_end):
    return lambda t: t/t_end

@dataclass
class Problem:
    coords: np.ndarray                 # (nnodes,3)
    elems: np.ndarray                  # (nelems,8)
    materials: list                    # [(umat, props, statev0), ...]
    disp_bcs: list                     # [(nodes, comp 0|1|2, value[, amplitude(t)])]
    point_loads: list = field(default_factory=list)  # same form; value per node
    elem_mat: np.ndarray = None        # material index per element
    t_end: float = 1.0
    dt: float = 0.1                    # initial increment
    dt_min: float = 1e-5
    dt_max: float = 0.1
    tol: float = 1e-8                  # relative residual
    max_iter: int = 12
    vtk: str = None                    # file prefix for ParaView output

def _dofs(entries, t_end):
    """Expand BC tuples into {dof: (value, amplitude)}."""
    out = {}
    for nodes, comp, value, *amp in entries:
        amp = amp[0] if amp else ramp(t_end)
        for n, v in zip(nodes, np.broadcast_to(value, len(nodes))):
            d = 3*int(n) + comp
            if d in out and out[d][0] != v:
                raise ValueError(f"conflicting values on node {n}, component {comp}")
            out[d] = (v, amp)
    return out

def assemble(p, edof, u, un, state, t, dt):
    ndof = u.size
    fint = np.zeros(ndof); vals = np.zeros((len(p.elems), 24, 24))
    new_state = []; stress = []
    for e, conn in enumerate(p.elems):
        mat = p.materials[0 if p.elem_mat is None else p.elem_mat[e]]
        fe, vals[e], s_new, sig = element(p.coords[conn], u[edof[e]].reshape(8, 3),
                                          un[edof[e]].reshape(8, 3), state[e], mat,
                                          t, dt)
        fint[edof[e]] += fe
        new_state.append(s_new); stress.append(sig)
    rows = np.repeat(edof, 24, axis=1).ravel()
    cols = np.tile(edof, (1, 24)).ravel()
    K = coo_matrix((vals.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()
    return fint, K, new_state, np.array(stress)

def solve(p):
    ndof = 3*len(p.coords)
    edof = np.array([[3*n+i for n in conn for i in range(3)] for conn in p.elems])
    fix = _dofs(p.disp_bcs, p.t_end); load = _dofs(p.point_loads, p.t_end)
    cdof = np.array(sorted(fix), dtype=int)
    free = np.setdiff1d(np.arange(ndof), cdof)

    def external(t):
        f = np.zeros(ndof)
        for d, (v, amp) in load.items():
            f[d] = v*amp(t)
        return f

    state = [np.tile(p.materials[0 if p.elem_mat is None else p.elem_mat[e]][2], (8, 1))
             for e in range(len(p.elems))]
    un = np.zeros(ndof); t = 0.0; dt = p.dt; inc = 0
    _, Kn, _, stress = assemble(p, edof, un, un, state, 0.0, p.dt)
    history = []; fint_n = np.zeros(ndof); fscale = 0.0

    while t < p.t_end*(1 - 1e-10):
        dt = min(dt, p.t_end - t)
        u = un.copy(); fext = external(t + dt)
        du_c = np.array([fix[d][0]*fix[d][1](t + dt) for d in cdof]) - un[cdof]
        R = -fext.copy()                 # predictor uses the last converged state
        R += fint_n
        K = Kn; converged = False
        try:
            with np.errstate(all="raise"):
                for it in range(1, p.max_iter + 1):
                    du = np.zeros(ndof); du[cdof] = du_c
                    du[free] = spsolve(K[free][:, free].tocsc(),
                                       -R[free] - K[free][:, cdof] @ du_c)
                    if not np.all(np.isfinite(du)):
                        raise MaterialError("singular stiffness (missing supports or limit load)")
                    u += du; du_c = np.zeros(len(cdof))
                    fint, K, new_state, stress = assemble(p, edof, u, un, state, t, dt)
                    R = fint - fext
                    fnow = max(np.linalg.norm(fint), np.linalg.norm(fext))
                    ref = max(fnow, 1e-2*fscale, 1e-8)
                    res = np.linalg.norm(R[free])/ref
                    print(f"    iter {it:2d}  residual {res:.2e}")
                    if res < p.tol:
                        converged = True
                        break
        except (MaterialError, FloatingPointError, np.linalg.LinAlgError) as err:
            print(f"    {err}")

        if not converged:
            dt *= 0.5
            print(f"  cutting increment to {dt:.3e}")
            if dt < p.dt_min:
                raise RuntimeError(f"no convergence; last converged time {t:.5f}")
            continue

        t += dt; inc += 1
        fscale = max(fscale, fnow)
        un, state, Kn, fint_n = u, new_state, K, fint
        reaction = np.where(np.isin(np.arange(ndof), cdof), fint - fext, 0.0)
        history.append(dict(t=t, u=u.reshape(-1, 3).copy(), reaction=reaction.reshape(-1, 3),
                            stress=stress, state=np.array(state)))
        print(f"increment {inc:3d} done, t = {t:.5f}")
        if p.vtk:
            write_vtk(f"{p.vtk}_{inc:04d}.vtk", p, history[-1])
        if it <= 4:
            dt = min(1.5*dt, p.dt_max)
    return history

def write_vtk(path, p, h):
    order = [0, 3, 7, 4, 1, 2, 6, 5]          # our node order -> VTK hexahedron
    ne, nn = len(p.elems), len(p.coords)
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\nfe\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {nn} double\n"); np.savetxt(f, p.coords)
        f.write(f"CELLS {ne} {9*ne}\n")
        np.savetxt(f, np.column_stack([np.full(ne, 8), p.elems[:, order]]), fmt="%d")
        f.write(f"CELL_TYPES {ne}\n" + "12\n"*ne)
        f.write(f"POINT_DATA {nn}\nVECTORS displacement double\n"); np.savetxt(f, h["u"])
        f.write(f"CELL_DATA {ne}\nTENSORS cauchy_stress double\n")
        np.savetxt(f, h["stress"].mean(axis=1).reshape(ne, 9))
        for k in range(h["state"].shape[2]):
            f.write(f"SCALARS statev{k} double 1\nLOOKUP_TABLE default\n")
            np.savetxt(f, h["state"][:, :, k].mean(axis=1))
