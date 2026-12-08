"""Rigorous physics and mathematical verification tests for IGRF-13 in astro-jax."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from astrojax.physics.earth import igrf
from astrojax.physics.earth.spherical_harmonics import schmidt_legendre


def test_schmidt_legendre_derivative_matches_autodiff():
    for theta_val in [0.25, 0.9, 1.57, 2.4]:
        theta = jnp.array(theta_val, dtype=jnp.float32)
        P, dP = schmidt_legendre(theta, degree=13)
        dP_ad = jax.jacfwd(lambda t: schmidt_legendre(t, degree=13)[0])(theta)
        assert jnp.allclose(dP, dP_ad, atol=1e-5, rtol=1e-5), f"dP mismatch at theta={theta_val}"


def test_igrf_secular_variation_does_not_collapse_post_2020():
    """Regression test for the 2022 bug that renamed '2020-25' SV (nT/yr) to epoch 2025."""
    coeffs = igrf.load_igrf13_coeffs()
    g_2020, _ = igrf.interpolate_coeffs(2020.0, coeffs)
    g_2025, _ = igrf.interpolate_coeffs(2025.0, coeffs)
    g_2026, _ = igrf.interpolate_coeffs(2026.0, coeffs)
    # g_1^0 in 2020 is -29404.8 nT with SV +5.7 nT/yr -> -29376.3 nT in 2025
    assert abs(float(g_2020[1, 0]) - (-29404.8)) < 1e-2
    assert abs(float(g_2025[1, 0]) - (-29404.8 + 5.0 * 5.7)) < 1e-1
    assert abs(float(g_2026[1, 0]) - (-29404.8 + 6.0 * 5.7)) < 1e-1


def test_igrf_spherical_field_matches_negative_gradient_of_potential():
    coeffs = igrf.load_igrf13_coeffs()
    r = jnp.array(igrf.IGRF_RE_M + 515_000.0)
    theta = jnp.array(1.1)
    phi = jnp.array(0.7)
    year = jnp.array(2026.0)

    B_sph = igrf.magnetic_field_spherical(r, theta, phi, year, coeffs)
    dV_dr, dV_dtheta, dV_dphi = jax.grad(
        lambda rr, tt, pp: igrf.magnetic_potential(rr, tt, pp, year, coeffs), argnums=(0, 1, 2)
    )(r, theta, phi)
    B_from_pot = jnp.stack([-dV_dr, -dV_dtheta / r, -dV_dphi / (r * jnp.sin(theta))])
    assert jnp.allclose(B_sph, B_from_pot, rtol=1e-4, atol=1e-10)


def test_igrf_satisfies_maxwell_vacuum_equations():
    """In vacuum outside Earth, B = -grad(V) with harmonic V must satisfy div(B)=0 and curl(B)=0."""
    coeffs = igrf.load_igrf13_coeffs()
    r_ecef = jnp.array([4.2e6, -3.5e6, 4.1e6])  # ~6830 km radius (~460 km LEO)
    J = jax.jacfwd(lambda x: igrf.magnetic_field_ecef(x, 2026.0, coeffs))(r_ecef)
    div_b = jnp.trace(J)
    curl_b = jnp.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    scale = jnp.linalg.norm(J)
    # Relative to Jacobian norm, div and curl should vanish to float32 precision
    assert float(jnp.abs(div_b) / scale) < 1e-4
    assert float(jnp.linalg.norm(curl_b) / scale) < 1e-4


def test_igrf_physical_earth_magnitudes_and_leo_strength():
    coeffs = igrf.load_igrf13_coeffs()
    # Equator at surface: ~25-42 uT, predominantly northward (-B_theta > 0)
    b_eq = igrf.magnetic_field_spherical(jnp.array(igrf.IGRF_RE_M), jnp.array(np.pi / 2), jnp.array(0.0), 2020.0, coeffs)
    b_eq_mag = float(jnp.linalg.norm(b_eq))
    assert 20e-6 < b_eq_mag < 45e-6, f"unexpected equatorial surface |B|={b_eq_mag}"
    assert float(-b_eq[1]) > 20e-6  # northward component positive

    # Near North Pole at surface: ~55-65 uT, predominantly downward (-B_r > 0 => B_r < 0)
    b_np = igrf.magnetic_field_spherical(jnp.array(igrf.IGRF_RE_M), jnp.array(0.05), jnp.array(0.0), 2020.0, coeffs)
    assert 50e-6 < float(jnp.linalg.norm(b_np)) < 68e-6
    assert float(b_np[0]) < -50e-6

    # 515 km LEO: ~20-50 uT
    b_leo = igrf.magnetic_field_ecef(jnp.array([igrf.IGRF_RE_M + 515_000.0, 0.0, 0.0]), 2026.0, coeffs)
    assert 18e-6 < float(jnp.linalg.norm(b_leo)) < 50e-6


def test_igrf_eci_rotation_preserves_norm():
    coeffs = igrf.load_igrf13_coeffs()
    r = jnp.array([5.0e6, 4.0e6, 2.5e6])
    b0 = igrf.magnetic_field_eci(r, 2026.0, 0.0, coeffs)
    b1 = igrf.magnetic_field_eci(r, 2026.0, 1.23, coeffs)
    # Rotating r into ECEF by different GMST samples a different longitude, but at the
    # rotated ECI point corresponding to the same ECEF location |B| must match identically.
    c, s = jnp.cos(1.23), jnp.sin(1.23)
    r_same_ecef = jnp.array([c * r[0] - s * r[1], s * r[0] + c * r[1], r[2]])
    b_same = igrf.magnetic_field_eci(r_same_ecef, 2026.0, 1.23, coeffs)
    assert jnp.allclose(jnp.linalg.norm(b0), jnp.linalg.norm(b_same), rtol=1e-5)
    assert jnp.isfinite(b1).all()
