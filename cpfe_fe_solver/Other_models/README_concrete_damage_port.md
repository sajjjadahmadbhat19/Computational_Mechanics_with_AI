# Concrete plastic-damage material port

## Files

- `vumat_concrete_damage.py`: new concrete material module implementing the driver's material contract.
- `vumat_crystal_plasticity.py`: copy of the uploaded copper module, included for the driver's default copper case.
- `exp_quasistatic_driver_C3D8_with_concrete.py`: driver with a selectable `concrete_damage` case, signed tension/compression loading, and a dynamic support-reaction calculation.

Place the Python files in the same directory. The driver imports the selected material module by its module name. The optional `neo_hookean` case still requires your existing `vumat_neo_hookean.py` module.

## Activate the concrete model

In the driver set:

```python
CASE = "concrete_damage"
```

Then fill the first eight entries of `CASES["concrete_damage"]["props"]` using the values from the Fortran UMAT's `PROPS` array:

| Fortran index | Python key | Meaning |
|---:|---|---|
| 1 | `E` | Young's modulus |
| 2 | `nu` | Poisson's ratio |
| 3 | `fco` | compressive strength parameter |
| 4 | `fto` | tensile strength parameter |
| 5 | `fb_fc` | biaxial/uniaxial compressive strength ratio |
| 6 | `ecc` | flow-potential eccentricity |
| 7 | `omega_deg` | dilation angle, degrees |
| 8 | `pkc` | source yield-surface parameter |
| 9–10 | `unused9`, `unused10` | not read by the supplied Fortran source |
| 11–12 | `rec_c`, `rec_t` | read by the source but not used in its constitutive calculations |

The material source uses MPa for stress and strain-like internal variables are dimensionless. The concrete example geometry uses mm and seconds. Keep all units consistent.

The concrete model's state variables are `ep_t`, `ep_c`, and `damage`. It does not define a `Wp` state variable, so the driver's `Wp` output column is zero for this model. Total internal work is still accumulated by the driver/material interface.

## Important implementation notes

The supplied Fortran file contains a hard-coded trial-stress override (`sig_tr(1) = -12.5`), resets `ep_t` and `ep_c` to zero, and calls `XIT` unconditionally. These debugging statements are not carried into the Python implementation.

The source UMAT is a small-strain constitutive update. To fit the driver's `F_old` / `F_new` interface, the Python material uses the logarithmic stretch increment from the polar decomposition of `F_new @ inv(F_old)`, performs the local update in the pre-increment frame, and transports the updated Cauchy stress with the incremental polar rotation. This is an objective corotational extension, not a bit-for-bit Abaqus finite-strain UMAT/VUMAT equivalence.

The material update is rate-independent; `dt` is accepted for interface compatibility but does not enter the source constitutive equations. The local plastic corrector solves the six equations for three principal stresses, tensile plastic strain, compressive plastic strain, and the plastic multiplier. The UMAT consistent tangent is omitted because the explicit driver does not use it.

The driver's concrete-case numerical density is only a starting mass-scaled value for the included 1 mm example. It is not the physical concrete density. Recheck the wave-stability timestep and the KE/IE ratio whenever material parameters, mesh size, loading rate, or numerical density are changed. Do not treat a successful run alone as validation; compare small-strain responses with a cleaned, executable reference UMAT and perform timestep/mass-scaling studies.
