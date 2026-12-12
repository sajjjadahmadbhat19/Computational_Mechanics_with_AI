"""Mesh helpers. Local node order is the one in dershapefunc.py.
From an Abaqus C3D8 connectivity use:  elems = abaqus_elems[:, [0,4,5,1,3,7,6,2]]"""
import numpy as np

def box_mesh(Lx, Ly, Lz, nx, ny, nz):
    X, Y, Z = np.meshgrid(np.linspace(0, Lx, nx+1), np.linspace(0, Ly, ny+1),
                          np.linspace(0, Lz, nz+1), indexing="ij")
    coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    nid = np.arange(len(coords)).reshape(nx+1, ny+1, nz+1)
    local = [(0,0,0), (0,0,1), (1,0,1), (1,0,0), (0,1,0), (0,1,1), (1,1,1), (1,1,0)]
    elems = np.array([[nid[i+a, j+b, k+c] for a, b, c in local]
                      for i in range(nx) for j in range(ny) for k in range(nz)])
    return coords, elems

def nodes_on(coords, axis, value):
    return np.where(np.isclose(coords[:, axis], value))[0]
