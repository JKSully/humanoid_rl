"""Comprehensive tests for MjlabViewerTransform and _NoOpPolicy.

Uses a mock viewer class so no real window/server ever opens.
Fixtures are defined locally so this file is self-contained and
does not depend on a shared conftest.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.spaces import Box, Dict, batch_space
from torch import Size
from torchrl.envs import TransformedEnv

from humanoid_rl.env._mjlab import MjlabWrapper
from humanoid_rl.env._viewer_transform import MjlabViewerTransform, _NoOpPolicy

# ---------------------------------------------------------------------------
# Constants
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
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=[1, 4, 16])
def num_envs(request: pytest.FixtureRequest) -> int:
    return request.param  # type: ignore[return-value]


@pytest.fixture
def wrapper(num_envs: int) -> MjlabWrapper:
    return MjlabWrapper(env=make_mock_env(num_envs), device="cpu")


@pytest.fixture
def viewer_instance() -> MagicMock:
    """A pre-constructed mock viewer object."""
    return MagicMock()


@pytest.fixture
def viewer_class(viewer_instance: MagicMock) -> MagicMock:
    """A mock class whose __call__ always returns the same viewer_instance."""
    vc = MagicMock(return_value=viewer_instance)
    # Set __name__ explicitly so MjlabViewerTransform.__repr__ can format it.
    vc.__name__ = "MockViewer"
    return vc


@pytest.fixture
def transform(viewer_class: MagicMock) -> MjlabViewerTransform:
    """MjlabViewerTransform backed by a mock viewer class."""
    return MjlabViewerTransform(viewer_class)


@pytest.fixture
def tenv(wrapper: MjlabWrapper, transform: MjlabViewerTransform) -> TransformedEnv:
    """TransformedEnv with the viewer transform attached."""
    return TransformedEnv(wrapper, transform)


# ---------------------------------------------------------------------------
# TestTransformInit
# ---------------------------------------------------------------------------


class TestTransformInit:
    def test_in_keys_empty(self, transform: MjlabViewerTransform) -> None:
        """Transform must declare no in_keys (pure side-effect)."""
        assert transform.in_keys == []

    def test_out_keys_empty(self, transform: MjlabViewerTransform) -> None:
        """Transform must declare no out_keys (pure side-effect)."""
        assert transform.out_keys == []

    def test_viewer_initially_none(self, transform: MjlabViewerTransform) -> None:
        """Viewer must not be constructed before the first reset or step."""
        assert transform.__dict__["_viewer"] is None

    def test_default_viewer_class_is_viser(self) -> None:
        """Constructing with no args must default to ViserPlayViewer."""
        t = MjlabViewerTransform()
        assert t._viewer_class.__name__ == "ViserPlayViewer"

    def test_viewer_kwargs_stored(self, viewer_class: MagicMock) -> None:
        """Extra kwargs passed to __init__ must be stored for forwarding."""
        t = MjlabViewerTransform(viewer_class, frame_rate=30)
        assert t._viewer_kwargs == {"frame_rate": 30}


# ---------------------------------------------------------------------------
# TestLazySetup
# ---------------------------------------------------------------------------


class TestLazySetup:
    def test_setup_not_called_before_reset_or_step(
        self, tenv: TransformedEnv, viewer_instance: MagicMock
    ) -> None:
        """viewer.setup() must not be called until the first reset or step."""
        assert viewer_instance.setup.call_count == 0

    def test_setup_called_on_first_reset(
        self, tenv: TransformedEnv, viewer_instance: MagicMock
    ) -> None:
        """viewer.setup() must be called exactly once on the first reset."""
        tenv.reset()
        assert viewer_instance.setup.call_count == 1

    def test_setup_called_once_after_multiple_resets(
        self, tenv: TransformedEnv, viewer_instance: MagicMock
    ) -> None:
        """viewer.setup() must not be called again on subsequent resets."""
        tenv.reset()
        tenv.reset()
        assert viewer_instance.setup.call_count == 1

    def test_setup_called_on_first_step(
        self,
        tenv: TransformedEnv,
        viewer_instance: MagicMock,
        num_envs: int,
    ) -> None:
        """viewer.setup() is called exactly once, whether triggered by step or reset."""
        td = tenv.reset()
        td.set("action", torch.zeros(num_envs, ACT_DIM))
        tenv.step(td)
        assert viewer_instance.setup.call_count == 1

    def test_viewer_constructed_with_mjlab_env(
        self, tenv: TransformedEnv, viewer_class: MagicMock
    ) -> None:
        """viewer_class must receive env= pointing to the underlying ManagerBasedRlEnv."""
        tenv.reset()
        assert viewer_class.call_args.kwargs["env"] is tenv.base_env._env

    def test_viewer_constructed_with_noop_policy(
        self, tenv: TransformedEnv, viewer_class: MagicMock
    ) -> None:
        """viewer_class must receive a _NoOpPolicy instance as policy=."""
        tenv.reset()
        assert isinstance(viewer_class.call_args.kwargs["policy"], _NoOpPolicy)

    def test_viewer_kwargs_forwarded(
        self,
        viewer_class: MagicMock,
        viewer_instance: MagicMock,
        wrapper: MjlabWrapper,
    ) -> None:
        """Extra kwargs must be forwarded verbatim to the viewer constructor."""
        t = MjlabViewerTransform(viewer_class, frame_rate=42)
        env = TransformedEnv(wrapper, t)
        env.reset()
        assert viewer_class.call_args.kwargs["frame_rate"] == 42


# ---------------------------------------------------------------------------
# TestSyncOnStep
# ---------------------------------------------------------------------------


class TestSyncOnStep:
    def test_sync_called_after_each_step(
        self,
        tenv: TransformedEnv,
        viewer_instance: MagicMock,
        num_envs: int,
    ) -> None:
        """sync_env_to_viewer must fire once per reset and once per step."""
        # TorchRL's GymLikeEnv._step mutates the returned obs dict in-place
        # (it encodes values and adds "reward", "done" etc. directly into it).
        # Using return_value means all calls share the same dict object, so
        # the second call sees stale keys and raises a KeyError.  side_effect
        # with a lambda guarantees a fresh dict on every invocation.
        tenv.base_env._env.step.side_effect = lambda _action: (
            {"policy": torch.zeros(num_envs, OBS_DIM)},
            torch.zeros(num_envs),
            torch.zeros(num_envs, dtype=torch.bool),
            torch.zeros(num_envs, dtype=torch.bool),
            {},
        )
        td = tenv.reset()
        td.set("action", torch.zeros(num_envs, ACT_DIM))
        tenv.step(td.clone())
        tenv.step(td.clone())
        tenv.step(td.clone())
        # 1 reset + 3 steps = 4 syncs
        assert viewer_instance.sync_env_to_viewer.call_count == 4

    def test_sync_called_on_reset(
        self, tenv: TransformedEnv, viewer_instance: MagicMock
    ) -> None:
        """sync_env_to_viewer must be called exactly once on a single reset."""
        tenv.reset()
        assert viewer_instance.sync_env_to_viewer.call_count == 1

    def test_tensordict_batch_size_unchanged_after_step(
        self, tenv: TransformedEnv, num_envs: int
    ) -> None:
        """step() output TensorDict must have batch_size == [num_envs]."""
        td = tenv.reset()
        td.set("action", torch.zeros(num_envs, ACT_DIM))
        out = tenv.step(td)
        assert out.batch_size == Size([num_envs])

    def test_tensordict_batch_size_unchanged_after_reset(
        self, tenv: TransformedEnv, num_envs: int
    ) -> None:
        """reset() output TensorDict must have batch_size == [num_envs]."""
        td = tenv.reset()
        assert td.batch_size == Size([num_envs])


# ---------------------------------------------------------------------------
# TestClose
# ---------------------------------------------------------------------------


class TestClose:
    def test_close_calls_viewer_close(
        self, tenv: TransformedEnv, viewer_instance: MagicMock
    ) -> None:
        """viewer.close() must be called exactly once when the env is closed."""
        tenv.reset()
        tenv.close()
        assert viewer_instance.close.call_count == 1

    def test_close_sets_viewer_to_none(
        self, tenv: TransformedEnv, transform: MjlabViewerTransform
    ) -> None:
        """After close(), the internal _viewer reference must be cleared."""
        tenv.reset()
        tenv.close()
        assert transform.__dict__["_viewer"] is None

    def test_close_before_setup_does_not_raise(
        self, transform: MjlabViewerTransform
    ) -> None:
        """Calling close() before any reset or step must be a safe no-op."""
        transform.close()

    def test_close_is_idempotent(
        self, tenv: TransformedEnv, viewer_instance: MagicMock
    ) -> None:
        """A second close() when _viewer is already None must not call viewer.close() again."""
        tenv.reset()
        tenv.close()
        tenv.close()
        assert viewer_instance.close.call_count == 1


# ---------------------------------------------------------------------------
# TestGetMjlabEnv
# ---------------------------------------------------------------------------


class TestGetMjlabEnv:
    def test_returns_underlying_mjlab_env(
        self, tenv: TransformedEnv, transform: MjlabViewerTransform
    ) -> None:
        """_get_mjlab_env() must return the exact ManagerBasedRlEnv from base_env._env."""
        assert transform._get_mjlab_env() is tenv.base_env._env


# ---------------------------------------------------------------------------
# TestRepr
# ---------------------------------------------------------------------------


class TestRepr:
    def test_repr_contains_viewer_class_name(
        self, transform: MjlabViewerTransform
    ) -> None:
        """repr() must include the viewer class name."""
        assert "MockViewer" in repr(transform)

    def test_repr_active_false_before_setup(
        self, transform: MjlabViewerTransform
    ) -> None:
        """repr() must show active=False before the viewer is constructed."""
        assert "active=False" in repr(transform)

    def test_repr_active_true_after_setup(
        self, tenv: TransformedEnv, transform: MjlabViewerTransform
    ) -> None:
        """repr() must show active=True after the viewer has been lazily initialised."""
        tenv.reset()
        assert "active=True" in repr(transform)


# ---------------------------------------------------------------------------
# TestNoOpPolicy
# ---------------------------------------------------------------------------


class TestNoOpPolicy:
    def test_noop_policy_raises_on_call(self) -> None:
        """_NoOpPolicy.__call__() must raise RuntimeError to make misuse obvious."""
        with pytest.raises(RuntimeError):
            _NoOpPolicy()(torch.zeros(4, OBS_DIM))
