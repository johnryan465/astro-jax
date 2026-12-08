# astro-jax

Vectorized JAX spacecraft dynamics simulator with IGRF-13 geomagnetic field, reaction wheels, magnetorquers, B-dot detumbling, and ESA OPS-SAT attitude control environments.

Modernized from the 2022 Oxford MSc thesis (*Reinforcement Learning for Space Operations*) onto Python 3.12 + JAX + Flax + `uv` (removing deprecated `brax-jumpy` and `distutils`).

## Key 2026 correctness fixes over the 2022 snapshot
- **IGRF-13 (`astrojax/physics/earth/igrf.py`, `spherical_harmonics.py`):**
  - Fixed Earth reference radius `a = 6371.2 km` (was typo'd as `6731.2 km`).
  - Fixed secular variation (`2020-25` in `nT/yr`) so post-2020 fields extrapolate via `g(2020) + (t - 2020) * sv` instead of treating SV as epoch 2025 values.
  - Replaced transposed orthonormal `lpmn_values` with exact Schmidt quasi-normalized recurrence $P_n^m(\cos\theta)$ and $dP_n^m/d\theta$ (verified against `jax.grad` and Maxwell's equations $\nabla \cdot B = 0, \nabla \times B = 0$).
  - Added exact spherical gradient metric factors $(-\partial V/\partial r,\, -\frac{1}{r}\partial V/\partial\theta,\, -\frac{1}{r\sin\theta}\partial V/\partial\phi)$ and ECEF/ECI frame transforms.
- **6-DOF Spacecraft Dynamics & Actuators (`astrojax/physics/dynamics.py`, `opssat.py`):**
  - Unified scalar-first `[w, x, y, z]` unit quaternions everywhere (`astrojax/math.py`).
  - RK4 integration with configurable physics substeps ($\Delta_S$ vs $\Delta_R$).
  - Full $3\times 3$ OPS-SAT FEA inertia tensor (corrected $10^{-3}\,\text{kg}\cdot\text{m}^2$ unit scale), gravity-gradient torque, J2 oblateness, reaction wheel momentum saturation, and IGRF-coupled magnetorquers ($\tau = m \times B$).
  - Classical rate-aided and pure-magnetometer B-dot detumbling baselines (`astrojax/controllers/bdot.py`).
- **OPS-SAT Vectorized Environment (`astrojax/env/opssat_env.py`):**
  - All three MSc missions (`inertial`, `nadir`, `detumbling`) with 15° Sun exclusion and 85% reaction-wheel saturation predicates.

## Running tests
```bash
pytest tests -v
```
