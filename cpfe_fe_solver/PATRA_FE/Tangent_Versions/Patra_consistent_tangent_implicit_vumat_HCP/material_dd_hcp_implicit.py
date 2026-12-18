"""
Links vumat_dd_crystal_plasticity_hcp_implicit.py (the implicit, Newton-Raphson update of
DDCPHCPStressUpdate.C for Mg: 18 slip + 6 twin systems) to the FE solver's umat contract,
the same way material_cpfe.umat_cpfe_explicit links the CPFE vumat. The vumat is called
unchanged, one integration point at a time.

Tangent (props["tangent"], default "cpp")
  "cpp"        the approximate tangent of DDCPHCPStressUpdate.C, computed inside the vumat
               (vumat(..., tangent=True)). One material call per Gauss point instead of ten.
  "numerical"  ddsdde = None: the solver perturbs F (consistent, but about 10x slower).

A RuntimeError raised by the vumat (sub-incrementation exhausted) becomes MaterialError,
so the solver cuts its time step.

mg_props(psi, theta, phi, **override) gives the magnesium constants of Mg_props.in
(it is the one of material_dd_hcp.py, which must be in the folder).

statev (159): same layout as vumat_dd_crystal_plasticity_hcp (PEEQ is statev149).
"""
import numpy as np
import vumat_dd_crystal_plasticity_hcp_implicit as vm
from material import MaterialError
from material_dd_hcp import mg_props          # noqa: F401  (re-exported for problem.py)


def hcp_implicit_material(props):
    """props: dict with the names in vm.PROPS_NAMES -> (umat, props, statev0)."""
    arr = np.array([props[k] for k in vm.PROPS_NAMES], dtype=float)
    p = dict(props, array=arr, tangent=props.get("tangent", "cpp"))
    return (umat_dd_hcp_implicit, p, vm.initial_state(1, arr)[0])


def umat_dd_hcp_implicit(F_old, F_new, statev, props, time, dtime):
    cpp = props["tangent"] == "cpp"
    try:
        with np.errstate(under="ignore"):        # exp() of large negative arguments underflows harmlessly
            out = vm.vumat(time + dtime, dtime, props["array"], F_old[None], F_new[None],
                           np.zeros((1, 3, 3)), statev[None], np.zeros(1), tangent=cpp)
    except (RuntimeError, np.linalg.LinAlgError) as err:
        raise MaterialError(str(err))
    return out[0][0], out[1][0], (out[3][0] if cpp else None)   # None: solver perturbs F
