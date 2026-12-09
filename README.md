# Astro JAX

A vectorized spacecraft dynamics simulator written in JAX for reinforcement learning in space operations, inspired by Brax.

## Features
- **IGRF-13 geomagnetic field** (`astrojax/physics/earth/igrf.py`, `spherical_harmonics.py`) with Schmidt quasi-normalized spherical harmonics and ECEF/ECI transforms.
- **6-DOF spacecraft dynamics & actuators** (`astrojax/physics/dynamics.py`, `opssat.py`): RK4 integration, full inertia tensor, gravity-gradient torque, J2 oblateness, reaction wheels with momentum saturation, and IGRF-coupled magnetorquers.
- **Classical B-dot detumbling baselines** (`astrojax/controllers/bdot.py`).
- **ESA OPS-SAT attitude control environments** (`astrojax/env/opssat_env.py`) for inertial pointing, nadir pointing, and detumbling with Sun exclusion and wheel saturation constraints.

## Running tests
```bash
pytest tests -v
```
