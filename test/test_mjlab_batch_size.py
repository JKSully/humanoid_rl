"""Tests for MjlabWrapper num_envs / batch_size handling.

Root problem: env.observation_space and env.action_space returned by
ManagerBasedRlEnv are *already batched* (batch_space() prepends num_envs to
every leaf shape before the wrapper ever sees them).  If _make_specs then
additionally prepends num_envs a second time the specs end up with shapes like
(num_envs, num_envs, obs_dim) instead of (num_envs, obs_dim).

Key invariants tested:
  * wrapper.batch_size == [num_envs]
  * Leaf observation spec shape == (num_envs, obs_dim)  — NOT double-batched
  * Action spec shape           == (num_envs, act_dim)  — NOT double-batched
  * observation_spec.rand()     produces (num_envs, obs_dim) tensors
  * rand_action()               produces (num_envs, act_dim) tensors
  * Reward / done spec shapes are correct
  * reset()  → TensorDict with batch_size=[num_envs]
  * step()   → TensorDict with batch_size=[num_envs], correct reward/done shapes
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.spaces import Box, Dict, batch_space
from torch import Size

from humanoid_rl.env._mjlab import MjlabWrapper

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OBS_DIM = 48
ACT_DIM = 12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_mock_env(
    num_envs: int,
    obs_dim: int = OBS_DIM,
    act_dim: int = ACT_DIM,
) -> MagicMock:
    """Return a MagicMock that passes ``isinstance(env, ManagerBasedRlEnv)``.

    Spaces are pre-batched exactly as ManagerBasedRlEnv._configure_gym_env_spaces
    does: batch_space() prepends *num_envs* to every leaf shape.
    """
    mock = MagicMock(spec=ManagerBasedRlEnv)
    mock.num_envs = num_envs

    # Pre-batched spaces (mjlab convention)
    mock.observation_space = batch_space(
        Dict(spaces={"policy": Box(shape=(obs_dim,), low=-1.0, high=1.0)}),
        num_envs,
    )
    mock.action_space = batch_space(
        Box(shape=(act_dim,), low=-1.0, high=1.0),
        num_envs,
    )

    # reset() returns (obs_dict, info)
    mock.reset.return_value = (
        {"policy": torch.zeros(num_envs, obs_dim)},
        {},
    )
    # step() returns (obs_dict, reward, terminated, truncated, info)
    mock.step.return_value = (
        {"policy": torch.zeros(num_envs, obs_dim)},
        torch.zeros(num_envs),
        torch.zeros(num_envs, dtype=torch.bool),
        torch.zeros(num_envs, dtype=torch.bool),
        {},
    )
    return mock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=[1, 4, 16])
def num_envs(request: pytest.FixtureRequest) -> int:
    return request.param  # type: ignore[return-value]


@pytest.fixture
def wrapper(num_envs: int) -> MjlabWrapper:
    mock = make_mock_env(num_envs)
    return MjlabWrapper(env=mock, device="cpu")


# ---------------------------------------------------------------------------
# Batch size
# ---------------------------------------------------------------------------


class TestBatchSize:
    def test_batch_size_equals_num_envs(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """wrapper.batch_size must equal [num_envs]."""
        assert wrapper.batch_size == Size([num_envs])

    def test_batch_size_is_one_dimensional(self, wrapper: MjlabWrapper) -> None:
        """batch_size should be 1-D (single leading environment dimension)."""
        assert len(wrapper.batch_size) == 1


# ---------------------------------------------------------------------------
# Observation spec
# ---------------------------------------------------------------------------


class TestObservationSpecShape:
    def test_composite_shape_equals_batch_size(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """The outer Composite observation_spec.shape must equal batch_size."""
        assert wrapper.observation_spec.shape == Size([num_envs])

    def test_leaf_shape_is_not_double_batched(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """Leaf spec shape must be (num_envs, obs_dim) — NOT (num_envs, num_envs, obs_dim).

        Failure here means _make_specs prepended num_envs to an already-batched space,
        doubling the batch dimension.
        """
        leaf = wrapper.observation_spec["policy"]
        assert leaf.shape == Size([num_envs, OBS_DIM]), (
            f"Expected shape ({num_envs}, {OBS_DIM}), got {leaf.shape}.\n"
            "This indicates double-batching: num_envs was prepended twice to the "
            "leaf spec shape because env.observation_space is already batched."
        )

    def test_num_envs_appears_once_in_leaf_shape(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """num_envs should not appear more than once in any leaf spec shape."""
        for key, leaf in wrapper.observation_spec.items(True, True):
            shape_list = list(leaf.shape)
            count = shape_list.count(num_envs)
            assert count <= 1, (
                f"Double-batching detected in obs leaf '{key}': "
                f"num_envs={num_envs} appears {count} times in shape {leaf.shape}."
            )

    def test_obs_rand_shape(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """observation_spec.rand() must produce (num_envs, obs_dim) tensors."""
        rand_td = wrapper.observation_spec.rand()
        assert rand_td["policy"].shape == Size([num_envs, OBS_DIM]), (
            f"observation_spec.rand() produced shape {rand_td['policy'].shape}; "
            f"expected ({num_envs}, {OBS_DIM})."
        )


# ---------------------------------------------------------------------------
# Action spec
# ---------------------------------------------------------------------------


class TestActionSpecShape:
    def test_action_spec_leading_dim_is_num_envs(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        assert wrapper.action_spec.shape[0] == num_envs

    def test_action_spec_shape_is_not_double_batched(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """Action spec shape must be (num_envs, act_dim) — NOT (num_envs, num_envs, act_dim)."""
        assert wrapper.action_spec.shape == Size([num_envs, ACT_DIM]), (
            f"Expected ({num_envs}, {ACT_DIM}), got {wrapper.action_spec.shape}.\n"
            "Double-batching: num_envs was prepended to an already-batched action space."
        )

    def test_rand_action_shape(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """rand_action() must produce action tensors of shape (num_envs, act_dim)."""
        ra = wrapper.rand_action()
        assert ra["action"].shape == Size([num_envs, ACT_DIM]), (
            f"rand_action() produced shape {ra['action'].shape}; "
            f"expected ({num_envs}, {ACT_DIM})."
        )


# ---------------------------------------------------------------------------
# Reward & done specs
# ---------------------------------------------------------------------------


class TestRewardAndDoneSpecShapes:
    def test_reward_spec_shape(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        assert wrapper.reward_spec.shape == Size([num_envs, 1])

    def test_done_spec_composite_shape(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        assert wrapper.done_spec.shape == Size([num_envs])

    @pytest.mark.parametrize("done_key", ["done", "terminated", "truncated"])
    def test_done_leaf_shape(
        self, wrapper: MjlabWrapper, num_envs: int, done_key: str
    ) -> None:
        assert wrapper.done_spec[done_key].shape == Size([num_envs, 1]), (
            f"done_spec['{done_key}'].shape expected ({num_envs}, 1), "
            f"got {wrapper.done_spec[done_key].shape}."
        )


# ---------------------------------------------------------------------------
# Reset output
# ---------------------------------------------------------------------------


class TestResetOutput:
    def test_reset_tensordict_batch_size(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """reset() must return a TensorDict with batch_size=[num_envs]."""
        td = wrapper.reset()
        assert td.batch_size == Size([num_envs])

    def test_reset_policy_obs_shape(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """Observation tensors from reset() must have shape (num_envs, obs_dim)."""
        td = wrapper.reset()
        obs = td.get("policy")
        assert obs is not None, "Key 'policy' missing from reset TensorDict"
        assert obs.shape == Size([num_envs, OBS_DIM])


# ---------------------------------------------------------------------------
# Step output
# ---------------------------------------------------------------------------


class TestStepOutput:
    @pytest.fixture
    def stepped_td(self, wrapper: MjlabWrapper, num_envs: int):
        td = wrapper.reset()
        td.set("action", torch.zeros(num_envs, ACT_DIM))
        return wrapper.step(td)

    def test_step_tensordict_batch_size(self, stepped_td, num_envs: int) -> None:
        """step() must return a TensorDict with batch_size=[num_envs]."""
        assert stepped_td.batch_size == Size([num_envs])

    def test_step_reward_shape(self, stepped_td, num_envs: int) -> None:
        """Reward tensor from step() must have shape (num_envs, 1)."""
        next_td = stepped_td.get("next", stepped_td)
        reward = next_td.get("reward")
        assert reward is not None, "No 'reward' key in step output"
        assert reward.shape == Size([num_envs, 1])

    def test_step_done_shape(self, stepped_td, num_envs: int) -> None:
        """Done tensor from step() must have shape (num_envs, 1)."""
        next_td = stepped_td.get("next", stepped_td)
        done = next_td.get("done")
        assert done is not None, "No 'done' key in step output"
        assert done.shape == Size([num_envs, 1])

    def test_step_terminated_shape(self, stepped_td, num_envs: int) -> None:
        """Terminated tensor from step() must have shape (num_envs, 1)."""
        next_td = stepped_td.get("next", stepped_td)
        terminated = next_td.get("terminated")
        assert terminated is not None, "No 'terminated' key in step output"
        assert terminated.shape == Size([num_envs, 1])
