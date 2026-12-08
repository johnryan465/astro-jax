"""Schmidt quasi-normalized associated Legendre functions P_n^m(cos theta) and dP_n^m/dtheta.

IGRF (International Geomagnetic Reference Field) uses Schmidt quasi-normalized associated
Legendre functions WITHOUT the Condon-Shortley (-1)^m phase:
    P_n^m(cos theta) = S_{n,m} * P_{n,m}^{unnorm}(cos theta)
where S_{n,0} = 1 and S_{n,m} = sqrt(2 * (n-m)! / (n+m)!) for m > 0.

Computing both P and dP/dtheta directly via the stable three-term Schmidt recurrence avoids
singularities at the poles (no division by sin theta) and avoids the orthonormal / Condon-
Shortley / transpose mismatch present in the 2022 implementation.
"""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("degree",))
def schmidt_legendre(theta: jnp.ndarray, degree: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Schmidt quasi-normalized P[n, m] and dP/dtheta[n, m] for 0 <= m <= n <= degree.

    Args:
        theta: Colatitude in radians, scalar in [0, pi].
        degree: Maximum spherical harmonic degree N (e.g. 13 for IGRF-13).

    Returns:
        (P, dP_dtheta), each of shape (degree + 1, degree + 1) indexed as [n, m],
        with entries for m > n equal to 0.
    """
    c = jnp.cos(theta)
    s = jnp.sin(theta)

    # Build Python lists of scalar JAX arrays and stack once at the end -- for degree <= 13
    # this unrolls cleanly at trace time into ~100 fused scalar XLA ops with zero scatter overhead.
    zero = jnp.zeros_like(theta)
    P = [[zero] * (degree + 1) for _ in range(degree + 1)]
    dP = [[zero] * (degree + 1) for _ in range(degree + 1)]

    P[0][0] = jnp.ones_like(theta)
    dP[0][0] = zero

    if degree >= 1:
        P[1][0] = c
        dP[1][0] = -s
        P[1][1] = s
        dP[1][1] = c

    for n in range(2, degree + 1):
        # Diagonal: m = n
        k_diag = math.sqrt((2 * n - 1) / (2 * n))
        P[n][n] = k_diag * s * P[n - 1][n - 1]
        dP[n][n] = k_diag * (c * P[n - 1][n - 1] + s * dP[n - 1][n - 1])

        # Sub-diagonal: m = n - 1
        k_sub = math.sqrt(2 * n - 1)
        P[n][n - 1] = k_sub * c * P[n - 1][n - 1]
        dP[n][n - 1] = k_sub * (-s * P[n - 1][n - 1] + c * dP[n - 1][n - 1])

        # General: 0 <= m <= n - 2
        for m in range(0, n - 1):
            denom = math.sqrt(n * n - m * m)
            a_nm = (2 * n - 1) / denom
            b_nm = math.sqrt((n - 1) ** 2 - m * m) / denom
            P[n][m] = a_nm * c * P[n - 1][m] - b_nm * P[n - 2][m]
            dP[n][m] = a_nm * (-s * P[n - 1][m] + c * dP[n - 1][m]) - b_nm * dP[n - 2][m]

    P_arr = jnp.stack([jnp.stack(row) for row in P])
    dP_arr = jnp.stack([jnp.stack(row) for row in dP])
    return P_arr, dP_arr
