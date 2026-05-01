from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.types import VecEnvObs, VecEnvStepReturn
from mjlab.tasks.registry import list_tasks, load_env_cfg
from torch import Size
from torchrl.data.tensor_specs import Bounded, Composite, Unbounded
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
        reward = reward.unsqueeze(-1)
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

    def _init_env(self) -> int | None:
        return self.seed

    def _add_batch_size_to_spec(self, spec):
        """Add batch size dimensions to a spec."""
        if isinstance(spec, Composite):
            # For composite specs, recursively add batch size to each sub-spec
            updated_specs = {}
            for key, sub_spec in spec.items():
                updated_specs[key] = self._add_batch_size_to_spec(sub_spec)
            return Composite(
                updated_specs,
                shape=Size([*self.batch_size]),
                device=spec.device,
            )
        elif isinstance(spec, Bounded):
            # For bounded specs, expand the bounds and shape
            new_shape = Size([*self.batch_size, *spec.shape])
            # Expand low and high to match new shape if needed
            low = spec.low
            high = spec.high
            # If low/high have shape equal to original spec shape, expand them
            if low.shape == spec.shape:
                low = low.expand(new_shape)
            if high.shape == spec.shape:
                high = high.expand(new_shape)
            return Bounded(
                low=low,
                high=high,
                shape=new_shape,
                dtype=spec.dtype,
                device=spec.device,
            )
        else:
            # For other tensor specs (Unbounded), reconstruct with new shape
            new_shape = Size([*self.batch_size, *spec.shape])
            return Unbounded(
                shape=new_shape,
                dtype=spec.dtype,
                device=spec.device,
            )

    def _make_specs(self, env: ManagerBasedRlEnv):
        obs_spec = _mjlab_space_to_torchrl_spec_transform(
            env.observation_space, device=self.device
        )
        self.observation_spec = self._add_batch_size_to_spec(obs_spec)

        act_spec = _mjlab_space_to_torchrl_spec_transform(
            env.action_space, device=self.device
        )
        self.action_spec = self._add_batch_size_to_spec(act_spec)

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
        **kwargs,
    ):
        cfg = load_env_cfg(task, play=True)

        env = ManagerBasedRlEnv(cfg=cfg, **kwargs)
        self.task = task
        super().__init__(env=env, **kwargs)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(env={self.env_name}, task={self.task_name}, batch_size={self.batch_size})"
