"""International Geomagnetic Reference Field (IGRF-13) in pure JAX.

Fixes all five physics bugs in the 2022 prototype:
  1. Reference radius a = 6371.2 km (was typo'd as 6731.2 km).
  2. Secular variation column '2020-25' is in nT/yr and is applied as
     g(t) = g(2020) + (t - 2020) * sv for t >= 2020 (was previously treated as year 2025).
  3. Exact Schmidt quasi-normalized P_n^m(cos theta) and dP_n^m/dtheta indexed as [n, m]
     (replaces orthonormal Condon-Shortley lpmn_values with transposed axes).
  4. Exact spherical gradient metric factors:
       B_r     = -dV/dr
       B_theta = -(1/r) * dV/dtheta
       B_phi   = -(1/(r * sin theta)) * dV/dphi
  5. No import-time side effects, no CWD-relative file reads, no pandas dependency.

All inputs/outputs in SI units (meters, radians, Tesla) unless explicitly noted.
"""

from __future__ import annotations

from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from astrojax.physics.earth.spherical_harmonics import schmidt_legendre

IGRF_DEGREE = 13
IGRF_RE_M = 6371200.0  # IGRF geomagnetic reference radius: 6371.2 km in meters
NT_TO_TESLA = 1e-9
OMEGA_EARTH = 7.2921150e-5  # rad/s, Earth sidereal rotation rate


@struct.dataclass
class IGRFCoeffs:
    epochs: jnp.ndarray  # (E,) main-field epoch years, e.g. 1900.0..2020.0
    g: jnp.ndarray  # (E, N+1, N+1) Gauss g_n^m coefficients in nT
    h: jnp.ndarray  # (E, N+1, N+1) Gauss h_n^m coefficients in nT
    sv_g: jnp.ndarray  # (N+1, N+1) secular variation dg/dt in nT/yr after last epoch
    sv_h: jnp.ndarray  # (N+1, N+1) secular variation dh/dt in nT/yr after last epoch


@lru_cache(maxsize=1)
def load_igrf13_coeffs(path: Path | None = None) -> IGRFCoeffs:
    """Parse igrf13coeffs.txt bundled next to this module into JAX arrays."""
    coeff_path = path if path is not None else Path(__file__).with_name("igrf13coeffs.txt")
    lines = coeff_path.read_text().splitlines()

    # Header line starting with 'g/h' lists epoch columns ending with the SV column '2020-25'
    header_idx = next(i for i, line in enumerate(lines) if line.lstrip().startswith("g/h"))
    cols = lines[header_idx].split()
    # cols[0]='g/h', cols[1]='n', cols[2]='m', cols[3:-1]=epochs, cols[-1]='2020-25' (SV)
    epoch_strs = cols[3:-1]
    epochs = np.array([float(y) for y in epoch_strs], dtype=np.float64)
    n_epochs = len(epochs)

    g = np.zeros((n_epochs, IGRF_DEGREE + 1, IGRF_DEGREE + 1), dtype=np.float64)
    h = np.zeros((n_epochs, IGRF_DEGREE + 1, IGRF_DEGREE + 1), dtype=np.float64)
    sv_g = np.zeros((IGRF_DEGREE + 1, IGRF_DEGREE + 1), dtype=np.float64)
    sv_h = np.zeros((IGRF_DEGREE + 1, IGRF_DEGREE + 1), dtype=np.float64)

    for line in lines[header_idx + 1 :]:
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        n = int(parts[1])
        m = int(parts[2])
        vals = np.array([float(v) for v in parts[3 : 3 + n_epochs]], dtype=np.float64)
        sv = float(parts[3 + n_epochs])
        if kind == "g":
            g[:, n, m] = vals
            sv_g[n, m] = sv
        elif kind == "h":
            h[:, n, m] = vals
            sv_h[n, m] = sv

    return IGRFCoeffs(
        epochs=jnp.asarray(epochs),
        g=jnp.asarray(g),
        h=jnp.asarray(h),
        sv_g=jnp.asarray(sv_g),
        sv_h=jnp.asarray(sv_h),
    )


@jax.jit
def interpolate_coeffs(year: jnp.ndarray | float, coeffs: IGRFCoeffs) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate Gauss coefficients (g, h) in nT at decimal year `year`.

    For years within [epochs[0], epochs[-1]], linearly interpolates between 5-year epochs.
    For years >= epochs[-1] (e.g. 2020..2026), applies secular variation linearly from the
    final epoch: g(t) = g(t_last) + (t - t_last) * sv_g.
    """
    year = jnp.asarray(year)
    last_epoch = coeffs.epochs[-1]
    n_epochs = coeffs.epochs.shape[0]
    grid_shape = coeffs.g.shape[1:]

    def interp_1d(fp):
        return jnp.interp(year, coeffs.epochs, fp)

    g_interp = jax.vmap(interp_1d, in_axes=1)(coeffs.g.reshape(n_epochs, -1)).reshape(grid_shape)
    h_interp = jax.vmap(interp_1d, in_axes=1)(coeffs.h.reshape(n_epochs, -1)).reshape(grid_shape)

    dt = jnp.maximum(year - last_epoch, 0.0)
    g_extrap = coeffs.g[-1] + dt * coeffs.sv_g
    h_extrap = coeffs.h[-1] + dt * coeffs.sv_h

    use_sv = year > last_epoch
    return jnp.where(use_sv, g_extrap, g_interp), jnp.where(use_sv, h_extrap, h_interp)


@partial(jax.jit, static_argnames=("degree",))
def magnetic_potential(
    r_m: jnp.ndarray,
    theta: jnp.ndarray,
    phi: jnp.ndarray,
    year: jnp.ndarray | float,
    coeffs: IGRFCoeffs,
    degree: int = IGRF_DEGREE,
) -> jnp.ndarray:
    """Geomagnetic scalar potential V(r, theta, phi, t) in Tesla * meters.

    V(r, theta, phi) = a * sum_{n=1}^N (a/r)^(n+1) sum_{m=0}^n [g_n^m cos(m phi) + h_n^m sin(m phi)] P_n^m(cos theta)
    """
    g, h = interpolate_coeffs(year, coeffs)
    g = g[: degree + 1, : degree + 1] * NT_TO_TESLA
    h = h[: degree + 1, : degree + 1] * NT_TO_TESLA

    P, _ = schmidt_legendre(theta, degree)
    n_idx = jnp.arange(degree + 1, dtype=r_m.dtype)
    m_idx = jnp.arange(degree + 1, dtype=r_m.dtype)

    # Radial factor (a/r)^(n+1), zeroed at n=0 (monopole term is absent in IGRF)
    radial = (IGRF_RE_M / r_m) ** (n_idx + 1.0)
    radial = radial.at[0].set(0.0)

    cos_mphi = jnp.cos(m_idx * phi)
    sin_mphi = jnp.sin(m_idx * phi)
    azim = g * cos_mphi[None, :] + h * sin_mphi[None, :]
    return IGRF_RE_M * jnp.sum(radial[:, None] * azim * P)


@partial(jax.jit, static_argnames=("degree",))
def magnetic_field_spherical(
    r_m: jnp.ndarray,
    theta: jnp.ndarray,
    phi: jnp.ndarray,
    year: jnp.ndarray | float,
    coeffs: IGRFCoeffs,
    degree: int = IGRF_DEGREE,
) -> jnp.ndarray:
    """Geomagnetic field vector [B_r, B_theta, B_phi] in Tesla in geocentric spherical coordinates.

    Args:
        r_m: Geocentric radius in meters (> 0).
        theta: Geocentric colatitude in radians in (0, pi) (0 = North Pole, pi/2 = Equator).
        phi: East longitude in radians.
        year: Decimal year (e.g. 2020.0 or 2026.0).
        coeffs: Loaded IGRFCoeffs pytree.

    Returns:
        Array [B_r, B_theta, B_phi] in Tesla (shape (3,)).
        Note: local NED components are B_north = -B_theta, B_east = B_phi, B_down = -B_r.
    """
    g, h = interpolate_coeffs(year, coeffs)
    g = g[: degree + 1, : degree + 1] * NT_TO_TESLA
    h = h[: degree + 1, : degree + 1] * NT_TO_TESLA

    P, dP = schmidt_legendre(theta, degree)
    n_idx = jnp.arange(degree + 1, dtype=r_m.dtype)
    m_idx = jnp.arange(degree + 1, dtype=r_m.dtype)

    radial = (IGRF_RE_M / r_m) ** (n_idx + 2.0)
    radial = radial.at[0].set(0.0)

    cos_mphi = jnp.cos(m_idx * phi)
    sin_mphi = jnp.sin(m_idx * phi)

    azim = g * cos_mphi[None, :] + h * sin_mphi[None, :]
    d_azim_dphi = m_idx[None, :] * (-g * sin_mphi[None, :] + h * cos_mphi[None, :])

    B_r = jnp.sum(((n_idx + 1.0) * radial)[:, None] * azim * P)
    B_theta = -jnp.sum(radial[:, None] * azim * dP)

    sin_theta = jnp.sin(theta)
    # Guard exact polar singularity (sin theta == 0) while preserving accuracy everywhere else
    safe_sin = jnp.where(jnp.abs(sin_theta) < 1e-12, 1e-12, sin_theta)
    B_phi = -jnp.sum(radial[:, None] * d_azim_dphi * P) / safe_sin
    return jnp.stack([B_r, B_theta, B_phi])


@partial(jax.jit, static_argnames=("degree",))
def magnetic_field_ecef(
    r_ecef_m: jnp.ndarray,
    year: jnp.ndarray | float,
    coeffs: IGRFCoeffs,
    degree: int = IGRF_DEGREE,
) -> jnp.ndarray:
    """Geomagnetic field vector [Bx, By, Bz] in Tesla in Earth-Centered Earth-Fixed (ECEF) frame."""
    x, y, z = r_ecef_m[0], r_ecef_m[1], r_ecef_m[2]
    r = jnp.linalg.norm(r_ecef_m)
    rho = jnp.hypot(x, y)
    theta = jnp.arctan2(rho, z)  # colatitude in [0, pi]
    phi = jnp.arctan2(y, x)  # east longitude in [-pi, pi]

    B_sph = magnetic_field_spherical(r, theta, phi, year, coeffs, degree=degree)
    B_r, B_theta, B_phi = B_sph[0], B_sph[1], B_sph[2]

    st, ct = jnp.sin(theta), jnp.cos(theta)
    sp, cp = jnp.sin(phi), jnp.cos(phi)

    Bx = B_r * st * cp + B_theta * ct * cp - B_phi * sp
    By = B_r * st * sp + B_theta * ct * sp + B_phi * cp
    Bz = B_r * ct - B_theta * st
    return jnp.stack([Bx, By, Bz])


@partial(jax.jit, static_argnames=("degree",))
def magnetic_field_eci(
    r_eci_m: jnp.ndarray,
    year: jnp.ndarray | float,
    gmst_rad: jnp.ndarray | float,
    coeffs: IGRFCoeffs,
    degree: int = IGRF_DEGREE,
) -> jnp.ndarray:
    """Geomagnetic field vector [Bx, By, Bz] in Tesla in Earth-Centered Inertial (ECI) frame.

    Rotates r_eci into ECEF by Greenwich Mean Sidereal Time `gmst_rad`, evaluates IGRF in
    ECEF, and rotates the resulting magnetic field back into ECI.
    """
    c, s = jnp.cos(gmst_rad), jnp.sin(gmst_rad)
    # R_z(+gmst) maps ECI -> ECEF
    r_ecef = jnp.stack([
        c * r_eci_m[0] + s * r_eci_m[1],
        -s * r_eci_m[0] + c * r_eci_m[1],
        r_eci_m[2],
    ])
    B_ecef = magnetic_field_ecef(r_ecef, year, coeffs, degree=degree)
    # R_z(-gmst) maps ECEF -> ECI
    return jnp.stack([
        c * B_ecef[0] - s * B_ecef[1],
        s * B_ecef[0] + c * B_ecef[1],
        B_ecef[2],
    ])
