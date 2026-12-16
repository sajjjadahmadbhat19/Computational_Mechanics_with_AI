"""
BCC DISLOCATION-DENSITY CRYSTAL PLASTICITY (tantalum, 24 slip systems) in the solver's
umat contract. The equations and constants are those of vumat_dd_crystal_plasticity_bcc.py,
which is imported unchanged. The local solve is the one of material_dd.py (backward Euler
in the slip increments, see there for what is implicit and which time step limits apply);
only the crystal changes: 24 systems, moduli and G evaluated at props["temp"].

statev (160): see vumat_dd_crystal_plasticity_bcc.STATE_NAMES; PEEQ is statev156.
"""
import vumat_dd_crystal_plasticity_bcc as bcc
from material_dd import dd_material


def dd_bcc_material(props):
    """props: dict with the names in bcc.PROPS_NAMES -> (umat, props, statev0)."""
    return dd_material(props, module=bcc)
