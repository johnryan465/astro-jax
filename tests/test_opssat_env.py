"""Tests for vectorized ESA OPS-SAT attitude control environment."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from astrojax import opssat
from astrojax.env import opssat_env as oe
from astrojax.physics.earth import igrf


@pytest.mark.parametrize("mission", ["inertial", "nadir", "detumbling"])
@pytest.mark.parametrize("use_rw,use_mtq", [(True, True), (True, False), (False, True)])
def test_opssat_env_all_missions_and_actuators_vmap_and_jit(mission, use_rw, use_mtq):
    coeffs = igrf.load_igrf13_coeffs()
    params = opssat.default_opssat_params()
    cfg = oe.OPSSATEnvConfig(mission=mission, horizon=10, use_rw=use_rw, use_mtq=use_mtq)
    act_dim = oe.action_dim(cfg)

    batch = 8
    rngs = jax.random.split(jax.random.PRNGKey(0), batch)
    states, obs = jax.jit(jax.vmap(lambda r: oe.reset(r, params, cfg, coeffs)))(rngs)
    assert obs.shape == (batch, oe.OBS_DIM)
    assert jnp.all(jnp.isfinite(obs))

    step_fn = jax.jit(jax.vmap(lambda s, a: oe.step(s, a, params, cfg, coeffs)))
    for i in range(cfg.horizon):
        actions = jax.random.uniform(jax.random.PRNGKey(i + 1), (batch, act_dim), minval=-1.0, maxval=1.0)
        states, obs, rewards, dones, info = step_fn(states, actions)
        assert obs.shape == (batch, oe.OBS_DIM)
        assert rewards.shape == (batch,)
        assert jnp.all(jnp.isfinite(obs))
        assert jnp.all(jnp.isfinite(rewards))
        if i < cfg.horizon - 1:
            assert not bool(jnp.any(dones))
        else:
            assert bool(jnp.all(dones))


def test_opssat_reset_starts_safe():
    coeffs = igrf.load_igrf13_coeffs()
    params = opssat.default_opssat_params()
    cfg = oe.OPSSATEnvConfig(mission="nadir")
    rngs = jax.random.split(jax.random.PRNGKey(7), 32)
    states, obs = jax.vmap(lambda r: oe.reset(r, params, cfg, coeffs))(rngs)
    # Last two elements of obs are [sun_margin, wheel_margin]
    assert jnp.all(obs[:, -2] >= 0.0)
    assert jnp.all(obs[:, -1] >= 0.0)
