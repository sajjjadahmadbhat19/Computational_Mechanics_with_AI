"""
Links vumat_dd_crystal_plasticity_bcc_implicit.py (the BCC DD vumat with the implicit,
backward-Euler stress update of DDCPStressUpdate.C) to the FE solver's umat contract,
the same way material_cpfe.umat_cpfe_explicit links the CPFE vumat. The vumat is called
unchanged, one integration point at a time.

Tangent (props["tangent"], default "cpp")
  "cpp"        the approximate tangent of DDCPStressUpdate.C, computed inside the vumat
               (vumat(..., tangent=True)). One material call per Gauss point instead of ten.
  "numerical"  ddsdde = None: the solver perturbs F (consistent, but about 10x slower).

A RuntimeError raised by the vumat (sub-incrementation exhausted) becomes MaterialError,
so the solver cuts its time step.

statev (160): same layout as vumat_dd_crystal_plasticity_bcc (PEEQ is statev156).
"""
import numpy as np
import vumat_dd_crystal_plasticity_bcc_implicit as vm
from material import MaterialError


def dd_bcc_implicit_material(props):
    """props: dict with the names in vm.PROPS_NAMES (+ optional "tangent") -> (umat, props, statev0)."""
    arr = np.array([props[k] for k in vm.PROPS_NAMES], dtype=float)
    q = vm.moduli_at_temperature(dict(props))                  # C11, C12, C44, G at props["temp"]
    p = dict(q, array=arr, C0=vm.elastic_tensor(q["C11"], q["C12"], q["C44"]),
             barrier=q["c_dF"]*q["G"]*q["b"]**3/(q["k_B"]*q["temp"]),
             tangent=props.get("tangent", "cpp"))
    return (umat_dd_bcc_implicit, p, vm.initial_state(1, arr)[0])


def umat_dd_bcc_implicit(F_old, F_new, statev, props, time, dtime):
    cpp = props["tangent"] == "cpp"
    try:
        with np.errstate(under="ignore"):
            out = vm.vumat(time + dtime, dtime, props["array"], F_old[None], F_new[None],
                           np.zeros((1, 3, 3)), statev[None], np.zeros(1), tangent=cpp)
    except (RuntimeError, np.linalg.LinAlgError) as err:
        raise MaterialError(str(err))
    return out[0][0], out[1][0], (out[3][0] if cpp else None)   # None: solver perturbs F
