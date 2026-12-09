import os
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkTextActor


# ------------------------------------------------------------
# 1. File names and animation settings
# ------------------------------------------------------------

filename = "Goss_Compression.xdmf"
gif_name = "Goss_Compression.gif"

deformation_scale = 1.0
fps = 20


# ------------------------------------------------------------
# 2. Read the XDMF index (XML) and the HDF5 data directly.
#    The VTK XDMF reader is not used.
# ------------------------------------------------------------

folder = os.path.dirname(os.path.abspath(filename))
root = ET.parse(filename).getroot()
h5_files = {}


def load(item):
    """Read an XDMF <DataItem>: inline text, or a pointer into HDF5."""
    if item.get("Format") == "XML":
        shape = [int(n) for n in item.get("Dimensions").split()]
        kind = int if item.get("NumberType") == "Int" else float
        return np.array(item.text.split(), dtype=kind).reshape(shape)
    import h5py                       # only needed for older .h5 results
    h5_name, path = item.text.strip().split(":", 1)
    if h5_name not in h5_files:
        h5_files[h5_name] = h5py.File(os.path.join(folder, h5_name), "r")
    return h5_files[h5_name][path][()]


def first_item(tag):
    for element in root.iter(tag):
        item = element.find("DataItem")
        if item is not None:
            return item
    raise RuntimeError("No {} data found in the XDMF file.".format(tag))


reference_points = np.asarray(load(first_item("Geometry")), dtype=float)
cells = np.asarray(load(first_item("Topology")), dtype=np.int64)

entries = []
for grid in root.iter("Grid"):
    time_tag = grid.find("Time")
    if time_tag is None:
        continue
    for attribute in grid.findall("Attribute"):
        if attribute.get("Name") == "Displacement":
            entries.append((float(time_tag.get("Value")),
                            attribute.find("DataItem")))


# ------------------------------------------------------------
# 3. Load all frames, dropping any that are defective
# ------------------------------------------------------------

times, frames, skipped = [], [], []

for i, (time, item) in enumerate(entries):
    try:
        current_u = np.asarray(load(item), dtype=float)
        if current_u.shape != reference_points.shape:
            raise ValueError("wrong shape {}".format(current_u.shape))
        if not np.isfinite(current_u).all():
            raise ValueError("contains NaN or Inf")
    except Exception as error:
        skipped.append(time)
        print("Skipping frame {} (t = {}): {}".format(i + 1, time, error))
        continue
    times.append(time)
    frames.append(current_u)

for h5_file in h5_files.values():
    h5_file.close()

print("Frames loaded: {}, skipped: {}".format(len(frames), len(skipped)))

if not frames:
    raise RuntimeError("No readable displacement frames found.")


# ------------------------------------------------------------
# 4. Global displacement range (fixed colour scale)
# ------------------------------------------------------------

global_max = max(np.linalg.norm(f, axis=1).max() for f in frames)

if global_max <= 0.0:
    global_max = 1.0e-12

print("Maximum displacement:", global_max)

u = frames[0]
cell_type = {4: pv.CellType.TETRA, 6: pv.CellType.WEDGE,
             8: pv.CellType.HEXAHEDRON}[cells.shape[1]]
mesh = pv.UnstructuredGrid({cell_type: cells}, reference_points)


# ------------------------------------------------------------
# 5. Create the deformed mesh
# ------------------------------------------------------------

deformed = mesh.copy()

deformed.points = (
    reference_points + deformation_scale * u
)

deformed.point_data["Displacement_Magnitude"] = np.linalg.norm(
    u, axis=1
)


# ------------------------------------------------------------
# 6. Set up the plotter
# ------------------------------------------------------------

plotter = pv.Plotter(window_size=(1200, 900))

plotter.set_background("white")

plotter.add_mesh(
    deformed,
    scalars="Displacement_Magnitude",
    cmap="jet",
    clim=(0.0, global_max),
    show_edges=False,
    scalar_bar_args={
        "title": "Displacement Magnitude",
        "vertical": True,
        "position_x": 0.85,
        "position_y": 0.15,
        "height": 0.7,
        "width": 0.08,
        "color": "black"
    }
)

plotter.add_axes()

# Box enclosing every frame, so the spreading specimen is never cut off
all_points = np.concatenate(
    [reference_points + deformation_scale * f for f in frames]
)
bounds = np.column_stack(
    [all_points.min(axis=0), all_points.max(axis=0)]
).ravel()

plotter.show_grid(
    bounds=bounds,
    color="black",
    xlabel="X",
    ylabel="Y",
    zlabel="Z"
)

# Cylinder axis (loading direction) is y: show it vertical
center = 0.5 * (bounds[0::2] + bounds[1::2])
size = np.linalg.norm(bounds[1::2] - bounds[0::2])
plotter.camera_position = [
    tuple(center + 2.2 * size * np.array([1.0, 0.6, 1.4]) / np.linalg.norm([1.0, 0.6, 1.4])),
    tuple(center),
    (0.0, 1.0, 0.0),
]


# ------------------------------------------------------------
# 7. Add a time label using vtkTextActor
# ------------------------------------------------------------

time_text = vtkTextActor()

time_text.SetInput(
    "Time = {:.6e} s".format(times[0])
)

time_text.GetTextProperty().SetFontSize(20)
time_text.GetTextProperty().SetColor(0.0, 0.0, 0.0)
time_text.GetTextProperty().SetBold(True)

time_text.SetPosition(20, 20)

plotter.add_actor(time_text)


# ------------------------------------------------------------
# 8. Open GIF writer
# ------------------------------------------------------------

plotter.open_gif(gif_name, fps=fps)


# ------------------------------------------------------------
# 9. Animate the transient solution
# ------------------------------------------------------------

for i, time in enumerate(times):

    print(
        "Rendering frame: {}/{} | Time = {:.6e} s".format(
            i + 1, len(times), time
        )
    )

    current_u = frames[i]

    # Update deformed coordinates
    deformed.points = (
        reference_points + deformation_scale * current_u
    )

    # Update displacement magnitude
    deformed.point_data["Displacement_Magnitude"] = np.linalg.norm(
        current_u, axis=1
    )

    # Update time annotation
    time_text.SetInput(
        "Time = {:.6e} s".format(time)
    )

    # Render and write frame
    plotter.render()
    plotter.write_frame()


# ------------------------------------------------------------
# 10. Close and save
# ------------------------------------------------------------

plotter.close()

print("Animation saved as:", gif_name)
