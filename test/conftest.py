"""Shared pytest fixtures for the humanoid_rl test suite."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.spaces import Box, Dict, batch_space

from humanoid_rl.env._mjlab import MjlabWrapper

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
OBS_DIM: int = 48
ACT_DIM: int = 12


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_mock_env(
    num_envs: int,
    obs_dim: int = OBS_DIM,
    act_dim: int = ACT_DIM,
) -> MagicMock:
    """Return a MagicMock that passes ``isinstance(env, ManagerBasedRlEnv)``.

    Spaces are pre-batched exactly as ManagerBasedRlEnv._configure_gym_env_spaces
    does: ``batch_space()`` prepends *num_envs* to every leaf shape.
    """
    mock = MagicMock(spec=ManagerBasedRlEnv)
    mock.num_envs = num_envs

    mock.observation_space = batch_space(
        Dict(spaces={"policy": Box(shape=(obs_dim,), low=-1.0, high=1.0)}),
        num_envs,
    )
    mock.action_space = batch_space(
        Box(shape=(act_dim,), low=-1.0, high=1.0),
        num_envs,
    )

    mock.reset.return_value = (
        {"policy": torch.zeros(num_envs, obs_dim)},
        {},
    )
    mock.step.return_value = (
        {"policy": torch.zeros(num_envs, obs_dim)},
        torch.zeros(num_envs),
        torch.zeros(num_envs, dtype=torch.bool),
        torch.zeros(num_envs, dtype=torch.bool),
        {},
    )
    return mock


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=[1, 4, 16])
def num_envs(request: pytest.FixtureRequest) -> int:
    return request.param  # type: ignore[return-value]


@pytest.fixture
def wrapper(num_envs: int) -> MjlabWrapper:
    return MjlabWrapper(env=make_mock_env(num_envs), device="cpu")
