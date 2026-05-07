"""TorchRL transform that renders the mjlab simulation via the built-in viewer."""

from __future__ import annotations

from typing import Any

from mjlab.viewer.base import BaseViewer
from mjlab.viewer.viser import ViserPlayViewer
from tensordict.base import TensorDictBase
from torchrl.envs.transforms import Transform


class MjlabViewerTransform(Transform):
    """Passive render transform — drives a mjlab viewer as a side-effect.

    Instead of running the viewer's own env/policy loop (``viewer.run()``),
    this transform simply calls ``viewer.sync_env_to_viewer()`` after every
    ``step`` and ``reset``.  TorchRL still drives the simulation.

    The viewer is constructed **lazily** on the first call, because it needs
    the underlying ``ManagerBasedRlEnv`` which is only reachable once the
    transform has been attached to a ``TransformedEnv``.

    Args:
        viewer_class: Viewer class to instantiate.  Defaults to
            :class:`~mjlab.viewer.viser.ViserPlayViewer`.
        **viewer_kwargs: Forwarded verbatim to the viewer constructor
            (``env`` and ``policy`` are set internally and must not be
            passed here).

    Example::

        from torchrl.envs import TransformedEnv
        from mjlab.viewer import ViserPlayViewer
        from humanoid_rl.env import MjlabWrapper, MjlabViewerTransform

        wrapped = MjlabWrapper(env=mjlab_env, device="cuda:0")
        vis_env = TransformedEnv(wrapped, MjlabViewerTransform(ViserPlayViewer))
        td = vis_env.reset()   # viser server starts, browser tab opens
        td = vis_env.step(td)  # viewer updates each step
        vis_env.close()        # viewer shuts down cleanly
    """

    def __init__(
        self,
        viewer_class: type[BaseViewer] = ViserPlayViewer,
        **viewer_kwargs: Any,
    ) -> None:
        # No in_keys / out_keys: this transform is a pure side-effect and
        # never reads from or writes to the TensorDict.
        super().__init__(in_keys=[], out_keys=[])
        self._viewer_class = viewer_class
        self._viewer_kwargs = viewer_kwargs
        # Stored in __dict__ to keep viewer out of nn.Module parameter tracking.
        self.__dict__["_viewer"] = None

    # ── Private helpers ──────────────────────────────────────────────────────

    def _get_mjlab_env(self):
        """Retrieve the ManagerBasedRlEnv from the parent transform chain.

        TransformedEnv.base_env  → MjlabWrapper
        MjlabWrapper._env        → ManagerBasedRlEnv
        """
        return self.container.base_env._env

    def _ensure_viewer(self) -> None:
        """Lazily construct and call setup() on the viewer (once only)."""
        if self.__dict__["_viewer"] is not None:
            return
        mjlab_env = self._get_mjlab_env()
        viewer = self._viewer_class(
            env=mjlab_env,
            policy=_NoOpPolicy(),
            **self._viewer_kwargs,
        )
        viewer.setup()
        self.__dict__["_viewer"] = viewer

    # ── TorchRL hooks ────────────────────────────────────────────────────────

    def _step(
        self,
        tensordict: TensorDictBase,
        next_tensordict: TensorDictBase,
    ) -> TensorDictBase:
        """Push simulation state to the viewer after each env step."""
        self._ensure_viewer()
        self.__dict__["_viewer"].sync_env_to_viewer()
        return next_tensordict

    def _reset(
        self,
        tensordict: TensorDictBase,
        tensordict_reset: TensorDictBase,
    ) -> TensorDictBase:
        """Push simulation state to the viewer after each env reset."""
        self._ensure_viewer()
        self.__dict__["_viewer"].sync_env_to_viewer()
        return tensordict_reset

    def close(self) -> None:
        """Shut down the viewer cleanly."""
        viewer = self.__dict__["_viewer"]
        if viewer is not None:
            viewer.close()
            self.__dict__["_viewer"] = None

    def __repr__(self) -> str:
        viewer_name = self._viewer_class.__name__
        active = self.__dict__["_viewer"] is not None
        return f"{self.__class__.__name__}(viewer_class={viewer_name}, active={active})"


class _NoOpPolicy:
    """Stub policy required by BaseViewer but never invoked in transform mode.

    ``BaseViewer.__init__`` requires a policy object, but in transform mode
    TorchRL drives the simulation and the viewer never calls policy(obs).
    Raising clearly here makes any accidental invocation obvious.
    """

    def __call__(self, obs: Any) -> Any:
        raise RuntimeError(
            "_NoOpPolicy should never be called in transform mode. "
            "The viewer is passive; TorchRL drives the simulation."
        )
