"""Save the von Mises stress from the VTK results as a GIF. Opens no window."""
from pathlib import Path
import sys
import numpy as np
import pyvista as pv


def von_mises(m):
    """Von Mises stress per cell, from whichever stress arrays the file holds."""
    data = {k.lower(): np.asarray(m.cell_data[k]) for k in m.cell_data.keys()}

    # 1) already computed by the solver
    for k in ("von_mises", "vonmises", "mises", "svm"):
        if k in data:
            return data[k].reshape(m.n_cells)

    # 2) one tensor array: Voigt (11, 22, 33, then shears) or full 3x3
    s = None
    for k in ("stress", "cauchy_stress", "cauchy", "sigma"):
        if k in data:
            a = data[k].reshape(m.n_cells, -1)
            if a.shape[1] == 6:
                s = a[:, [0, 1, 2]], a[:, [3, 4, 5]]
            elif a.shape[1] == 9:
                t = a.reshape(-1, 3, 3)
                t = 0.5 * (t + t.transpose(0, 2, 1))
                s = t[:, [0, 1, 2], [0, 1, 2]], t[:, [0, 0, 1], [1, 2, 2]]
            break

    # 3) six separate scalar arrays
    if s is None:
        for names in (("s11", "s22", "s33", "s12", "s13", "s23"),
                      ("sxx", "syy", "szz", "sxy", "sxz", "syz"),
                      ("sigma_xx", "sigma_yy", "sigma_zz",
                       "sigma_xy", "sigma_xz", "sigma_yz")):
            if all(n in data for n in names):
                a = np.column_stack([data[n] for n in names])
                s = a[:, :3], a[:, 3:]
                break

    if s is None:
        raise SystemExit("No stress array found. Cell arrays: "
                         f"{list(m.cell_data.keys())}; point arrays: "
                         f"{list(m.point_data.keys())}")

    normal, shear = s
    s11, s22, s33 = normal.T
    return np.sqrt(0.5 * ((s11 - s22)**2 + (s22 - s33)**2 + (s33 - s11)**2)
                   + 3.0 * (shear**2).sum(axis=1))


def save_gif(prefix="cpfe", gif=None, fps=10):
    gif = gif or f"{prefix}_vonmises.gif"
    folder = Path(__file__).resolve().parent
    files = sorted(folder.glob(f"{prefix}_[0-9]*.vtk"))
    if not files:
        raise SystemExit(f"No {prefix}_*.vtk files in {folder}. Run problem.py first.")

    frames = []
    for f in files:
        m = pv.read(f)
        m.cell_data["mises"] = von_mises(m)   # per cell, before any averaging
        m = m.cell_data_to_point_data().warp_by_vector("displacement")
        for normal in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):  # 1/8 model -> full bar
            m = m.merge(m.reflect(normal, point=(0, 0, 0)))
        frames.append(m)
    vmax = max(m["mises"].max() for m in frames)

    pl = pv.Plotter(off_screen=True, notebook=False, window_size=(900, 800))
    pl.set_background("white")
    pl.view_vector((1.0, -1.6, 0.6), viewup=(0, 0, 1))
    pl.open_gif(str(folder / gif), fps=fps)

    def draw(m):
        pl.add_mesh(m, name="body", scalars="mises", clim=[0, vmax], cmap="turbo",
                    show_edges=True, lighting=False, reset_camera=False,
                    scalar_bar_args=dict(title="von Mises", color="black", vertical=True,
                                         position_x=0.85, position_y=0.2,
                                         height=0.6, width=0.08, fmt="%.3g"))

    draw(frames[-1])
    pl.reset_camera()                                     # frame on the final shape
    for m in frames + [frames[-1]]*10:                    # pause on the final result
        draw(m)
        pl.write_frame()
    pl.close()
    print("saved", folder / gif)


if __name__ == "__main__":
    save_gif(*sys.argv[1:2])            # python plot_vonmises.py cpfe | j2 | neohooke
