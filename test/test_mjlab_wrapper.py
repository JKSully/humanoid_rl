"""Comprehensive tests for MjlabWrapper behaviour not covered by test_mjlab_batch_size.py.

Sections:
  1  - _check_kwargs validation
  2  - _output_transform unit tests
  3  - _reset_output_transform unit tests
  4  - Device propagation
  5  - _build_env
  6  - _set_seed
  7  - __repr__
  8  - _make_specs with a plain Box observation space
  9  - _make_specs with a multi-key Dict observation space
  10 - End-to-end step value propagation
  11 - Sequential steps
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.spaces import Box, Dict, batch_space
from torch import Size

from humanoid_rl.env._mjlab import MjlabWrapper

from .conftest import ACT_DIM, OBS_DIM, make_mock_env

# ---------------------------------------------------------------------------
# Module-level helpers (used by multiple sections)
# ---------------------------------------------------------------------------


def _make_box_obs_wrapper(num_envs: int) -> MjlabWrapper:
    """Return a MjlabWrapper whose observation space is a plain Box (not Dict)."""
    mock = MagicMock(spec=ManagerBasedRlEnv)
    mock.num_envs = num_envs
    mock.observation_space = batch_space(
        Box(shape=(OBS_DIM,), low=-1.0, high=1.0), num_envs
    )
    mock.action_space = batch_space(Box(shape=(ACT_DIM,), low=-1.0, high=1.0), num_envs)
    mock.reset.return_value = (
        {"observation": torch.zeros(num_envs, OBS_DIM)},
        {},
    )
    mock.step.return_value = (
        {"observation": torch.zeros(num_envs, OBS_DIM)},
        torch.zeros(num_envs),
        torch.zeros(num_envs, dtype=torch.bool),
        torch.zeros(num_envs, dtype=torch.bool),
        {},
    )
    return MjlabWrapper(env=mock, device="cpu")


def _make_multikey_dict_wrapper(num_envs: int, critic_dim: int = 16) -> MjlabWrapper:
    """Return a wrapper whose obs space is a Dict with 'policy' and 'critic' keys."""
    mock = MagicMock(spec=ManagerBasedRlEnv)
    mock.num_envs = num_envs
    mock.observation_space = batch_space(
        Dict(
            spaces={
                "policy": Box(shape=(OBS_DIM,), low=-1.0, high=1.0),
                "critic": Box(shape=(critic_dim,), low=-1.0, high=1.0),
            }
        ),
        num_envs,
    )
    mock.action_space = batch_space(Box(shape=(ACT_DIM,), low=-1.0, high=1.0), num_envs)
    mock.reset.return_value = (
        {
            "policy": torch.zeros(num_envs, OBS_DIM),
            "critic": torch.zeros(num_envs, critic_dim),
        },
        {},
    )
    mock.step.return_value = (
        {
            "policy": torch.zeros(num_envs, OBS_DIM),
            "critic": torch.zeros(num_envs, critic_dim),
        },
        torch.zeros(num_envs),
        torch.zeros(num_envs, dtype=torch.bool),
        torch.zeros(num_envs, dtype=torch.bool),
        {},
    )
    return MjlabWrapper(env=mock, device="cpu")


def _output_transform_inputs(num_envs: int):
    """Return controlled tensors suitable for calling _output_transform."""
    obs = {"policy": torch.zeros(num_envs, OBS_DIM)}
    reward = torch.zeros(num_envs)
    terminated = torch.zeros(num_envs, dtype=torch.bool)
    truncated = torch.zeros(num_envs, dtype=torch.bool)
    info: dict = {}
    return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# Section 1 — _check_kwargs validation
# ---------------------------------------------------------------------------


class TestCheckKwargs:
    def test_missing_env_key_raises_type_error(self, wrapper: MjlabWrapper) -> None:
        """Calling _check_kwargs with no 'env' key must raise TypeError mentioning 'env'."""
        with pytest.raises(TypeError, match="env"):
            wrapper._check_kwargs({})

    def test_wrong_env_type_raises_type_error(self, wrapper: MjlabWrapper) -> None:
        """Passing a non-ManagerBasedRlEnv raises TypeError mentioning 'ManagerBasedRlEnv'."""
        with pytest.raises(TypeError, match="ManagerBasedRlEnv"):
            wrapper._check_kwargs({"env": object()})

    def test_valid_env_does_not_raise(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """A properly constructed mock env must pass _check_kwargs without exception."""
        wrapper._check_kwargs({"env": make_mock_env(num_envs)})  # must not raise


# ---------------------------------------------------------------------------
# Section 2 — _output_transform unit tests
# ---------------------------------------------------------------------------


class TestOutputTransform:
    def test_reward_is_unsqueezed_to_N_1(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """reward shape (N,) must be unsqueezed to (N, 1) by _output_transform."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert result[1].shape == Size([num_envs, 1])

    def test_reward_values_preserved(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """Non-zero reward values must be unchanged after unsqueeze."""
        obs, _, terminated, truncated, info = _output_transform_inputs(num_envs)
        reward = torch.full((num_envs,), 7.5)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert torch.all(result[1] == 7.5)

    def test_done_equals_terminated_or_truncated(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """done must equal terminated | truncated for mixed boolean inputs."""
        obs, reward, _, _, info = _output_transform_inputs(num_envs)
        terminated = torch.tensor(
            [True, False] * (num_envs // 2) + [False] * (num_envs % 2), dtype=torch.bool
        )
        truncated = torch.tensor(
            [False, True] * (num_envs // 2) + [False] * (num_envs % 2), dtype=torch.bool
        )
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        # result indices: obs=0, reward=1, terminated=2, truncated=3, done=4, info=5
        expected_done = terminated | truncated
        assert torch.equal(result[4], expected_done)

    def test_done_when_only_terminated(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """All terminated=True, truncated=False → done must be all True."""
        obs, reward, _, _, info = _output_transform_inputs(num_envs)
        terminated = torch.ones(num_envs, dtype=torch.bool)
        truncated = torch.zeros(num_envs, dtype=torch.bool)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert torch.all(result[4])

    def test_done_when_only_truncated(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """terminated=False, all truncated=True → done must be all True."""
        obs, reward, _, _, info = _output_transform_inputs(num_envs)
        terminated = torch.zeros(num_envs, dtype=torch.bool)
        truncated = torch.ones(num_envs, dtype=torch.bool)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert torch.all(result[4])

    def test_done_when_neither(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """Both terminated=False and truncated=False → done must be all False."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert not torch.any(result[4])

    def test_terminated_output_is_clone(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """Output terminated tensor must be a clone, not the same object as input."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert result[2] is not terminated

    def test_truncated_output_is_clone(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """Output truncated tensor must be a clone, not the same object as input."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert result[3] is not truncated

    def test_done_output_is_clone(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """Output done tensor must be a distinct tensor (clone of the intermediate)."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        # done should not be the same object as terminated or truncated
        assert result[4] is not terminated
        assert result[4] is not truncated

    def test_info_is_passed_through_unchanged(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """info dict must be the exact same object (identity) in the output."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert result[5] is info

    def test_obs_is_passed_through_unchanged(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """obs dict must be the exact same object (identity) in the output."""
        obs, reward, terminated, truncated, info = _output_transform_inputs(num_envs)
        result = wrapper._output_transform((obs, reward, terminated, truncated, info))
        assert result[0] is obs


# ---------------------------------------------------------------------------
# Section 3 — _reset_output_transform unit tests
# ---------------------------------------------------------------------------


class TestResetOutputTransform:
    def test_returns_obs_unchanged(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """_reset_output_transform must return obs as the same object."""
        obs = {"policy": torch.zeros(num_envs, OBS_DIM)}
        info: dict = {}
        result = wrapper._reset_output_transform((obs, info))
        assert result[0] is obs

    def test_returns_info_unchanged(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """_reset_output_transform must return info as the same object."""
        obs = {"policy": torch.zeros(num_envs, OBS_DIM)}
        info: dict = {"extra": 1}
        result = wrapper._reset_output_transform((obs, info))
        assert result[1] is info

    def test_returns_two_element_tuple(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """_reset_output_transform must return a 2-element tuple."""
        obs = {"policy": torch.zeros(num_envs, OBS_DIM)}
        info: dict = {}
        result = wrapper._reset_output_transform((obs, info))
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Section 4 — Device propagation
# ---------------------------------------------------------------------------


class TestDeviceHandling:
    def test_cpu_device_is_set(self, num_envs: int) -> None:
        """MjlabWrapper(device='cpu') must have wrapper.device == torch.device('cpu')."""
        mock = make_mock_env(num_envs)
        w = MjlabWrapper(env=mock, device="cpu")
        assert w.device == torch.device("cpu")

    def test_obs_spec_device_matches_wrapper(self, wrapper: MjlabWrapper) -> None:
        """observation_spec.device must equal wrapper.device."""
        assert wrapper.observation_spec.device == wrapper.device

    def test_action_spec_device_matches_wrapper(self, wrapper: MjlabWrapper) -> None:
        """action_spec.device must equal wrapper.device."""
        assert wrapper.action_spec.device == wrapper.device

    def test_reward_spec_device_matches_wrapper(self, wrapper: MjlabWrapper) -> None:
        """reward_spec.device must equal wrapper.device."""
        assert wrapper.reward_spec.device == wrapper.device

    def test_done_spec_device_matches_wrapper(self, wrapper: MjlabWrapper) -> None:
        """done_spec.device must equal wrapper.device."""
        assert wrapper.done_spec.device == wrapper.device


# ---------------------------------------------------------------------------
# Section 5 — _build_env
# ---------------------------------------------------------------------------


class TestBuildEnv:
    def test_returns_env_object(self, wrapper: MjlabWrapper, num_envs: int) -> None:
        """_build_env(env=mock) must return exactly the mock that was passed in."""
        mock = make_mock_env(num_envs)
        result = wrapper._build_env(env=mock)
        assert result is mock

    def test_extra_kwargs_are_ignored(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """_build_env with extra keyword arguments must not raise."""
        mock = make_mock_env(num_envs)
        wrapper._build_env(
            env=mock, extra_param="ignored", another=42
        )  # must not raise


# ---------------------------------------------------------------------------
# Section 6 — _set_seed
# ---------------------------------------------------------------------------


class TestSetSeed:
    def test_set_seed_creates_rng_attribute(self, wrapper: MjlabWrapper) -> None:
        """After _set_seed(42), wrapper must have an 'rng' attribute."""
        wrapper._set_seed(42)
        assert hasattr(wrapper, "rng")

    def test_rng_is_torch_generator(self, wrapper: MjlabWrapper) -> None:
        """wrapper.rng set by _set_seed must be a torch.Generator instance."""
        wrapper._set_seed(42)
        assert isinstance(wrapper.rng, torch.Generator)


# ---------------------------------------------------------------------------
# Section 7 — __repr__
# ---------------------------------------------------------------------------


class TestRepr:
    def test_repr_contains_batch_size(
        self, wrapper: MjlabWrapper, num_envs: int
    ) -> None:
        """repr(wrapper) must contain the string representation of num_envs."""
        assert str(num_envs) in repr(wrapper)

    def test_repr_contains_class_name(self, wrapper: MjlabWrapper) -> None:
        """repr(wrapper) must contain the class name 'MjlabWrapper'."""
        assert "MjlabWrapper" in repr(wrapper)


# ---------------------------------------------------------------------------
# Section 8 — _make_specs with a plain Box observation space
# ---------------------------------------------------------------------------


class TestMakeSpecsBoxObsSpace:
    def test_box_obs_key_is_observation(self, num_envs: int) -> None:
        """A Box obs space must appear under the key 'observation' in observation_spec."""
        w = _make_box_obs_wrapper(num_envs)
        assert "observation" in w.observation_spec.keys()

    def test_box_obs_leaf_shape(self, num_envs: int) -> None:
        """Box obs leaf spec must have shape (num_envs, OBS_DIM)."""
        w = _make_box_obs_wrapper(num_envs)
        assert w.observation_spec["observation"].shape == Size([num_envs, OBS_DIM])

    def test_box_obs_composite_shape(self, num_envs: int) -> None:
        """The outer Composite observation_spec.shape must equal Size([num_envs])."""
        w = _make_box_obs_wrapper(num_envs)
        assert w.observation_spec.shape == Size([num_envs])


# ---------------------------------------------------------------------------
# Section 9 — _make_specs with a multi-key Dict observation space
# ---------------------------------------------------------------------------

_CRITIC_DIM = 16


class TestMakeSpecsMultiKeyDict:
    def test_all_keys_present_in_obs_spec(self, num_envs: int) -> None:
        """Both 'policy' and 'critic' keys must appear in observation_spec."""
        w = _make_multikey_dict_wrapper(num_envs, critic_dim=_CRITIC_DIM)
        keys = list(w.observation_spec.keys())
        assert "policy" in keys
        assert "critic" in keys

    def test_each_leaf_has_correct_shape(self, num_envs: int) -> None:
        """policy leaf → (N, OBS_DIM); critic leaf → (N, _CRITIC_DIM)."""
        w = _make_multikey_dict_wrapper(num_envs, critic_dim=_CRITIC_DIM)
        assert w.observation_spec["policy"].shape == Size([num_envs, OBS_DIM])
        assert w.observation_spec["critic"].shape == Size([num_envs, _CRITIC_DIM])


# ---------------------------------------------------------------------------
# Section 10 — End-to-end step value propagation
# ---------------------------------------------------------------------------


class TestStepValuePropagation:
    def _wrapper_with_step_return(
        self,
        num_envs: int,
        reward_val: float = 0.0,
        terminated: bool = False,
        truncated: bool = False,
    ) -> MjlabWrapper:
        """Create a wrapper whose mock step() returns the given scalars for all envs."""
        mock = make_mock_env(num_envs)
        mock.step.return_value = (
            {"policy": torch.zeros(num_envs, OBS_DIM)},
            torch.full((num_envs,), reward_val),
            torch.full((num_envs,), terminated, dtype=torch.bool),
            torch.full((num_envs,), truncated, dtype=torch.bool),
            {},
        )
        return MjlabWrapper(env=mock, device="cpu")

    def _do_step(self, wrapper: MjlabWrapper, num_envs: int):
        td = wrapper.reset()
        td.set("action", torch.zeros(num_envs, ACT_DIM))
        stepped = wrapper.step(td)
        return stepped.get("next", stepped)

    def test_nonzero_reward_propagates(self, num_envs: int) -> None:
        """A mock reward of 3.5 must appear in next['reward'] after step()."""
        w = self._wrapper_with_step_return(num_envs, reward_val=3.5)
        next_td = self._do_step(w, num_envs)
        assert torch.all(next_td["reward"] == 3.5)

    def test_terminated_true_propagates(self, num_envs: int) -> None:
        """Mock terminated=True must result in next['terminated'] being all True."""
        w = self._wrapper_with_step_return(num_envs, terminated=True, truncated=False)
        next_td = self._do_step(w, num_envs)
        assert torch.all(next_td["terminated"])

    def test_truncated_only_sets_done_true(self, num_envs: int) -> None:
        """truncated=True, terminated=False → next['done'] all True, next['terminated'] all False."""
        w = self._wrapper_with_step_return(num_envs, terminated=False, truncated=True)
        next_td = self._do_step(w, num_envs)
        assert torch.all(next_td["done"])
        assert not torch.any(next_td["terminated"])

    def test_terminated_and_truncated_both_true(self, num_envs: int) -> None:
        """Both terminated=True and truncated=True → next['done'] and next['terminated'] both True."""
        w = self._wrapper_with_step_return(num_envs, terminated=True, truncated=True)
        next_td = self._do_step(w, num_envs)
        assert torch.all(next_td["done"])
        assert torch.all(next_td["terminated"])


# ---------------------------------------------------------------------------
# Section 11 — Sequential steps
# ---------------------------------------------------------------------------


class TestSequentialSteps:
    @pytest.fixture
    def _stepped_three(self, num_envs: int):
        """Return a list of three consecutive step outputs.

        Uses side_effect (not return_value) so that each call to mock.step()
        produces a *fresh* dict, preventing TorchRL from seeing its own
        previously-injected 'reward'/'done' keys when it mutates the obs dict
        in-place during _step().
        """
        mock = make_mock_env(num_envs)
        mock.step.side_effect = lambda _action: (
            {"policy": torch.zeros(num_envs, OBS_DIM)},
            torch.zeros(num_envs),
            torch.zeros(num_envs, dtype=torch.bool),
            torch.zeros(num_envs, dtype=torch.bool),
            {},
        )
        wrapper = MjlabWrapper(env=mock, device="cpu")
        results = []
        td = wrapper.reset()
        obs_keys = list(wrapper.observation_spec.keys())
        for _ in range(3):
            td.set("action", torch.zeros(num_envs, ACT_DIM))
            stepped = wrapper.step(td)
            results.append(stepped)
            # Extract only observation keys from "next" so the next step input
            # doesn't include reward/done keys from the previous output.
            next_td = stepped.get("next", stepped)
            td = next_td.select(*obs_keys)
        return results, num_envs

    def test_three_consecutive_steps_keep_batch_size(self, _stepped_three) -> None:
        """batch_size must remain [num_envs] across three consecutive step() calls."""
        results, num_envs = _stepped_three
        for i, stepped in enumerate(results):
            assert stepped.batch_size == Size([num_envs]), (
                f"Step {i + 1}: expected batch_size {Size([num_envs])}, "
                f"got {stepped.batch_size}"
            )

    def test_three_consecutive_steps_keep_reward_shape(self, _stepped_three) -> None:
        """next['reward'].shape must be (num_envs, 1) for each of three consecutive steps."""
        results, num_envs = _stepped_three
        for i, stepped in enumerate(results):
            next_td = stepped.get("next", stepped)
            reward = next_td["reward"]
            assert reward.shape == Size([num_envs, 1]), (
                f"Step {i + 1}: expected reward shape ({num_envs}, 1), "
                f"got {reward.shape}"
            )
