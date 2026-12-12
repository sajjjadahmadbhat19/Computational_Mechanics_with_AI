"""Generality checks for explicit_solver.py (short crystal-plasticity runs)."""

import numpy as np

import explicit_solver as fe
import vumat_crystal_plasticity as cp
from run_one_element import CASES

PROPS = CASES["crystal_cu"]["props"]
STRAIN, RATE, RAMP = 0.02, 1.0e-3, 5.0
T = STRAIN / RATE + 0.5 * RAMP


def run(n=1, rho=4.0e2, distort=False, two_sections=False):
    nodes, cells = fe.box_mesh(1.0, 1.0, 1.0, n, n, n)
    if distort:                                    # move the interior node
        i = np.flatnonzero(np.all(np.isclose(nodes, 0.5), axis=1))
        nodes[i] += [0.08, -0.06, 0.05]
    bcs = [fe.BC(fe.nodes_on(nodes, k, 0.0), k) for k in range(3)]
    bcs.append(fe.BC(fe.nodes_on(nodes, 0, 1.0), 0,
                     fe.constant_rate(RATE, RAMP, T), name="grip"))
    if two_sections:
        half = np.arange(len(cells)) % 2 == 0
        secs = [fe.Section(cp, PROPS, rho, np.flatnonzero(half)),
                fe.Section(cp, PROPS, rho, np.flatnonzero(~half))]
    else:
        secs = [fe.Section(cp, PROPS, rho)]
    model = fe.Model(nodes, cells, secs, bcs)
    h = fe.solve(model, T, dt_max=0.004, print_every=0)
    return (np.array([x["t"] for x in h]),
            np.array([x["reaction"]["grip"] for x in h]), h[-1])


if __name__ == "__main__":
    t, ref, last = run()
    print("1 element: final force %.4f N" % ref[-1])
    for label, kw in (("2x2x2", dict(n=2)),
                      ("2x2x2 distorted", dict(n=2, distort=True)),
                      ("2x2x2 two sections", dict(n=2, two_sections=True))):
        tk, R, _ = run(**kw)
        R = np.interp(t, tk, R)            # step count can differ
        late = t > 2 * RAMP
        print("%-20s final %.4f N, max diff after ramp %.2e"
              % (label, R[-1], np.max(np.abs(R - ref)[late] / ref[late])))

    # effect of mass scaling on the single element
    _, heavy, _ = run(rho=4.0e4)
    for lo, hi in ((0.5, RAMP), (RAMP, 2 * RAMP), (2 * RAMP, T)):
        m = (t >= lo) & (t <= hi)
        print("rho 4e4 vs 4e2, t in [%.1f, %.1f] s: max diff %.2e"
              % (lo, hi, np.max(np.abs(heavy - ref)[m] / ref[m])))
