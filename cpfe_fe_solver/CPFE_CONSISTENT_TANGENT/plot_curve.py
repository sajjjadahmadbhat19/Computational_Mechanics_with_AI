"""Axial true stress vs. axial log strain for one element. Saves a PNG and a CSV.

python plot_curve.py [prefix] [cell_id]
"""
from pathlib import Path
import re
import sys
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")                     # opens no window
import matplotlib.pyplot as plt


def axial_stress(m, cell, ax):
    """Normal stress along axis ax (0, 1, 2) in one cell."""
    data = {k.lower(): np.asarray(m.cell_data[k]) for k in m.cell_data.keys()}
    for k in ("stress", "cauchy_stress", "cauchy", "sigma"):
        if k in data:
            a = data[k].reshape(m.n_cells, -1)
            if a.shape[1] in (6, 9):      # Voigt (normals first) or full 3x3
                return a[cell, ax if a.shape[1] == 6 else 4 * ax]
    c = "xyz"[ax]
    for k in (f"s{ax+1}{ax+1}", f"s{c}{c}", f"sigma_{c}{c}"):
        if k in data:
            return data[k][cell]
    raise SystemExit(f"No stress array found. Cell arrays: {list(m.cell_data.keys())}")


def main(prefix="cpfe", cell=None):
    folder = Path(__file__).resolve().parent
    files = sorted(folder.glob(f"{prefix}_[0-9]*.vtk"),
                   key=lambda f: int(re.findall(r"\d+", f.stem)[-1]))   # by step number
    if not files:
        raise SystemExit(f"No {prefix}_*.vtk files in {folder}. Run problem.py first.")

    # loading axis: the direction of the largest displacement in the last step
    last = pv.read(files[-1])
    ax = int(np.abs(last["displacement"]).max(axis=0).argmax())
    L0 = np.ptp(last.points[:, ax])       # undeformed length of the modelled part

    # default: the element nearest the origin (centre of the full bar)
    if cell is None:
        cell = np.linalg.norm(last.cell_centers().points, axis=1).argmin()
    cell = int(cell)

    strain, stress = [], []
    for f in files:
        m = pv.read(f)
        u = m.point_data["displacement"][:, ax]
        du = u[np.abs(u).argmax()]        # applied end displacement, keeps sign
        strain.append(np.log1p(du / L0))  # log strain = ln(1 + engineering strain)
        stress.append(axial_stress(m, cell, ax))

    np.savetxt(folder / f"{prefix}_curve.csv", np.column_stack([strain, stress]),
               delimiter=",", header="log_strain,true_stress", comments="")

    fig, a = plt.subplots(figsize=(6, 4.5))
    a.plot(strain, stress, "o-", ms=3)
    a.set_xlabel("Axial log strain")
    a.set_ylabel("Axial true stress (solver units)")
    a.set_title(f"{prefix}: element {cell}, {'xyz'[ax]}-axis")
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / f"{prefix}_curve.png", dpi=200)
    print(f"saved {prefix}_curve.png and .csv (axis {'xyz'[ax]}, element {cell})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
