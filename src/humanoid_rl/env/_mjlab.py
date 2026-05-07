from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.types import VecEnvObs, VecEnvStepReturn
from mjlab.tasks.registry import list_tasks, load_env_cfg
from torch import Size
from torchrl.data.tensor_specs import Composite, Unbounded
from torchrl.envs.libs.gym import GymLikeEnv
from torchrl.envs.utils import _classproperty

from ._utils import _mjlab_space_to_torchrl_spec_transform


class MjlabWrapper(GymLikeEnv):
    """A wrapper for IsaacLab environments.

    Args:
        env (scripts_mjlab.envs.ManagerBasedRLEnv or equivalent): the environment instance to wrap.
        categorical_action_encoding (bool, optional): if ``True``, categorical
            specs will be converted to the TorchRL equivalent (:class:`torchrl.data.Categorical`),
            otherwise a one-hot encoding will be used (:class:`torchrl.data.OneHot`).
            Defaults to ``False``.
        allow_done_after_reset (bool, optional): if ``True``, it is tolerated
            for envs to be ``done`` just after :meth:`reset` is called.
            Defaults to ``False``.

    For other arguments, see the :class:`torchrl.envs.GymWrapper` documentation.

    """

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        *,
        categorical_action_encoding: bool = False,
        allow_done_after_reset: bool = True,
        convert_actions_to_numpy: bool = False,
        device: torch.device | None = None,
        **kwargs,
    ):
        if device is None:
            device = torch.device("cuda:0")
        if env is not None:
            kwargs.setdefault("env", env)
        super().__init__(
            device=device,
            categorical_action_encoding=categorical_action_encoding,
            allow_done_after_reset=allow_done_after_reset,
            convert_actions_to_numpy=convert_actions_to_numpy,
            batch_size=Size([env.num_envs]),
            **kwargs,
        )

    def _output_transform(self, step_outputs_tuple: VecEnvStepReturn):  # type: ignore[override]
        # print("_output_transform: {}".format(step_outputs_tuple))
        observations, reward, terminated, truncated, info = step_outputs_tuple
        done = terminated | truncated
        reward = reward.unsqueeze(-1)  # to get to (num_envs, 1)
        return (
            observations,
            reward,
            terminated.clone(),
            truncated.clone(),
            done.clone(),
            info,
        )

    def _build_env(self, **kwargs) -> ManagerBasedRlEnv:
        env: ManagerBasedRlEnv = kwargs.pop("env")
        # Handle pixel-only observations

        # Handle rendering transforms
        return env

    def _check_kwargs(self, kwargs: dict):
        if "env" not in kwargs:
            raise TypeError("Could not find environment key 'env' in kwargs.")
        env = kwargs["env"]
        if not isinstance(env, ManagerBasedRlEnv):
            raise TypeError(
                "Expected environment to be an instance of ManagerBasedRlEnv, got: {}".format(
                    type(env)
                )
            )

    def _reset(self, tensordict=None, **kwargs):
        """Handle full and partial resets.

        ``ManagerBasedRlEnv`` runs with ``auto_reset=True``: when an episode
        ends, the environment resets itself *inside* ``step()`` and returns
        post-reset observations immediately.  TorchRL's collector therefore
        calls a *partial* reset (``select_reset_only=True``) for the done
        environments even though their observations are already refreshed.

        For partial resets we skip the explicit ``env.reset()`` call and
        return the current tensordict unchanged — the observations are already
        correct.  Full resets (no mask, or all-True mask) are forwarded to
        ``GymLikeEnv._reset`` as normal.
        """
        if tensordict is not None:
            reset_mask = tensordict.get("_reset", None)
            if reset_mask is not None and not reset_mask.all():
                # Partial reset — already handled inside mjlab's step().
                # Strip the _reset key and return as-is.
                return tensordict.exclude("_reset")
        return super()._reset(tensordict, **kwargs)

    def _init_env(self) -> int | None:
        return self.seed

    def _make_specs(self, env: ManagerBasedRlEnv):
        # env.observation_space and env.action_space are *already batched*:
        # ManagerBasedRlEnv._configure_gym_env_spaces calls batch_space() which
        # prepends num_envs to every leaf shape before the wrapper ever sees them.
        # We must NOT prepend batch_size a second time.
        obs_spec = _mjlab_space_to_torchrl_spec_transform(
            env.observation_space, device=self.device
        )
        # Leaf specs already carry (num_envs, *feature_shape).  Just wrap the
        # Composite with the correct batch shape without touching the leaves.
        if isinstance(obs_spec, Composite):
            self.observation_spec = Composite(
                dict(obs_spec.items()),
                shape=Size([*self.batch_size]),
                device=self.device,
            )
        else:
            self.observation_spec = Composite(
                {"observation": obs_spec},
                shape=Size([*self.batch_size]),
                device=self.device,
            )

        act_spec = _mjlab_space_to_torchrl_spec_transform(
            env.action_space, device=self.device
        )
        # act_spec shape is already (num_envs, act_dim) — use as-is.
        self.action_spec = act_spec

        done_spec = Unbounded(
            shape=Size((*self.batch_size, 1)), dtype=torch.bool, device=self.device
        )

        self.done_spec = Composite(
            done=done_spec.clone(),
            truncated=done_spec.clone(),
            terminated=done_spec.clone(),
            shape=Size([*self.batch_size]),
            device=self.device,
        )

        self.reward_spec = Unbounded(
            shape=Size((*self.batch_size, 1)), dtype=torch.float32, device=self.device
        )

    def _reset_output_transform(self, step_outputs_tuple: VecEnvObs) -> tuple:  # type: ignore[override]
        observations, info = step_outputs_tuple
        return observations, info

    def _set_seed(self, seed: int | None):
        rng = torch.manual_seed(seed)
        # Warp rng?
        self.rng = rng

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(env={self._env}, batch_size={self.batch_size})"
        )


class MjlabGymEnv(MjlabWrapper):
    @_classproperty
    def available_envs(cls) -> list[str]:
        return list_tasks()

    def __init__(
        self,
        task: str,
        *,
        num_envs: int,
        nconmax: int | None = None,
        **kwargs,
    ):
        cfg = load_env_cfg(task, play=True)
        cfg.scene.num_envs = num_envs

        if nconmax is not None:
            cfg.sim.nconmax = nconmax

        env = ManagerBasedRlEnv(cfg=cfg, **kwargs)
        self.task = task
        super().__init__(env=env, **kwargs)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(env={self.env_name}, task={self.task_name}, batch_size={self.batch_size})"
