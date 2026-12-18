"""Save the VTK results as a GIF. Opens no window."""
from pathlib import Path
import sys
import numpy as np
import pyvista as pv


def save_gif(prefix="mg_c", gif=None, fps=10):
    gif = gif or f"{prefix}.gif"
    folder = Path(__file__).resolve().parent
    files = sorted(folder.glob(f"{prefix}_[0-9]*.vtk"))
    if not files:
        raise SystemExit(f"No {prefix}_*.vtk files in {folder}. Run problem.py first.")

    frames = []
    for f in files:
        m = pv.read(f)
        # equivalent plastic strain: statev48 (CPFE), statev84 (DD), statev156 (Ta), statev149 (Mg), statev9 (J2), none (neo-Hookean)
        key = {"cpfe": "statev48", "dd": "statev84", "ta": "statev156", "ta_be": "statev156", "mg_c": "statev149", "mg_a": "statev149", "mg_c_be": "statev149", "mg_a_be": "statev149", "j2": "statev9"}.get(prefix)
        key = key if key in m.cell_data else None
        m.cell_data["peeq"] = m.cell_data[key] if key else np.zeros(m.n_cells)
        m = m.cell_data_to_point_data().warp_by_vector("displacement")
        for normal in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):  # 1/8 model -> full bar
            m = m.merge(m.reflect(normal, point=(0, 0, 0)))
        frames.append(m)
    vmax = max(m["peeq"].max() for m in frames)

    pl = pv.Plotter(off_screen=True, notebook=False, window_size=(900, 800))
    pl.set_background("white")
    pl.view_vector((1.0, -1.6, 0.6), viewup=(0, 0, 1))
    pl.open_gif(str(folder / gif), fps=fps)

    def draw(m):
        pl.add_mesh(m, name="body", scalars="peeq", clim=[0, vmax], cmap="turbo",
                    show_edges=True, lighting=False, reset_camera=False,
                    scalar_bar_args=dict(title="peeq", color="black", vertical=True,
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
    save_gif(*sys.argv[1:2])                  # python plot.py cpfe | dd | ta | mg_c | mg_a | j2 | neohooke
