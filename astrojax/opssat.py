"""ESA OPS-SAT physical parameters and mission constants (from MSc thesis opssat.tex).

Note on inertia tensor units:
  `msc-report/opssat.tex` lists the deployed ESA FEA inertia matrix with diagonal entries
  [65.77296, 56.47602, 16.50073] labeled as kg*m^2. For a 5.78 kg 3U CubeSat (~10x10x30 cm
  with deployed solar arrays), physically those numbers are in 10^-3 kg*m^2 (i.e. g*m^2),
  corresponding to [0.06577, 0.05648, 0.01650] kg*m^2 (which also satisfies the rigid-body
  triangle inequality I_y + I_z > I_x). That 10^-3 unit fix is applied here.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from astrojax.physics.dynamics import SpacecraftParams

OPSSAT_MASS_KG = 5.77763
OPSSAT_ALTITUDE_M = 515_000.0  # 515 km polar LEO (launched Dec 2019)
OPSSAT_INCLINATION_RAD = math.radians(97.4)  # sun-synchronous polar LEO

# Deployed FEA inertia tensor in kg*m^2 (scaled by 1e-3 from opssat.tex g*m^2 values)
OPSSAT_INERTIA_KGM2 = (
    (0.06577296, 0.000002580676, -0.0002336325),
    (0.000002580676, 0.05647602, 0.00005447529),
    (-0.0002336325, 0.00005447529, 0.01650073),
)

# Mission tolerances & safety thresholds from opssat.tex / experiments.tex
OPSSAT_SUN_EXCLUSION_RAD = math.radians(15.0)  # 15 deg minimum angle to Sun
OPSSAT_WHEEL_SAT_FRAC = 0.85  # 85% of max wheel momentum considered saturated
OPSSAT_POINTING_TOL_RAD = math.radians(5.0)  # 5 deg acceptable inertial/nadir pointing error
OPSSAT_DETUMBLE_TOL_RAD_S = 0.1  # 0.1 rad/s acceptable detumbled angular rate


def default_opssat_params(
    rw_max_torque: float = 1.0e-3,  # N*m (iADCS-100 class; opssat.tex notes 0.087 mN*m RW1)
    rw_max_momentum: float = 5.0e-3,  # N*m*s
    mtq_max_dipole: float = 0.2,  # A*m^2 (GomSpace 1U air-core magnetorquer panels)
    epoch_year: float = 2026.0,
    gmst0_rad: float = 0.0,
    gravity_gradient_enabled: bool = True,
    j2_enabled: bool = True,
    igrf_degree: int = 13,
) -> SpacecraftParams:
    inertia = jnp.array(OPSSAT_INERTIA_KGM2)
    return SpacecraftParams(
        inertia=inertia,
        inv_inertia=jnp.linalg.inv(inertia),
        rw_max_torque=rw_max_torque,
        rw_max_momentum=rw_max_momentum,
        mtq_max_dipole=mtq_max_dipole,
        epoch_year=epoch_year,
        gmst0_rad=gmst0_rad,
        gravity_gradient_enabled=gravity_gradient_enabled,
        j2_enabled=j2_enabled,
        igrf_degree=igrf_degree,
    )
