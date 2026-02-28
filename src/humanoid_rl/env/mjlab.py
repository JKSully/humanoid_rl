from __future__ import annotations

import importlib.util
import types
import warnings

import gymnasium as gym
import mjlab  # Not lazy loading
import numpy as np
import torch
from packaging import version
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Bounded, Composite, TensorSpec, Unbounded
from torchrl.envs.batched_envs import ParallelEnv
from torchrl.envs.common import _EnvPostInit, _EnvWrapper

from ._utils import _extract_spec, _observation_to_tensordict

_DEFAULT_CACHE_CLEAR_FREQUENCY = 20


class _MjlabMeta(_EnvPostInit):
    def __call__(cls, *args, num_workers: int | None = None, **kwargs):
        if num_workers is None:
            num_workers = kwargs.pop("num_workers", 1)
        else:
            kwargs.pop("num_workers", None)

        num_workers = int(num_workers)

        if cls.__name__ == "MjlabEnv" and num_workers > 1:
            env_name = args[0] if len(args) >= 1 else kwargs.get("env_name")

            env_kwargs = {k: v for k, v in kwargs.items() if k != "env_name"}

            def make_env(_env_name=env_name, _kwargs=env_kwargs):
                return cls(_env_name, num_workers=1, **_kwargs)

            return ParallelEnv(num_workers, make_env)

        return super().__call__(*args, **kwargs)


class MjlabWrapper(_EnvWrapper):
    git_url = "https://github.com/mujocolab/mjlab"

    libname = "mjlab"

    def __init__(
        self,
        env=None,
        categorical_action_encoding: bool = False,
        cache_clear_frequency: int | None = None,
        **kwargs,
    ):
        if env is not None:
            kwargs["env"] = env
        self._seed_calls_reset = None
        self._categorical_action_encoding = categorical_action_encoding

        if cache_clear_frequency in (False,):
            self._cache_clear_frequency = _DEFAULT_CACHE_CLEAR_FREQUENCY
        elif cache_clear_frequency in (None, True):
            self._cache_clear_frequency = _DEFAULT_CACHE_CLEAR_FREQUENCY
        else:
            self._cache_clear_frequency = cache_clear_frequency

        self._step_count = 0
        super().__init__(**kwargs)

    def _check_kwargs(self, kwargs: dict):

        import mjlab.envs.manager_based_rl_env

        mjlab = self.lib
        if version.parse(mjlab.__version__) < version.parse("1.0.0"):
            raise ImportError("mjlab v1.0.0 or greater is required.")

        if "env" not in kwargs:
            raise TypeError("Could not find environment key 'env' in kwargs.")
        env = kwargs["env"]
        if not isinstance(env, mjlab.envs.ManagerBasedRlEnv):
            raise TypeError("env is not of type mjlab.envs.Env")

    def _build_env(
        self,
        **kwargs,
    ) -> gym.Env:
        env = kwargs.get("env", None)
        if not isinstance(env, gym.Env):
            raise TypeError("env is not of type gym.Env")
        self.env = env
        self._seed = kwargs.get("seed", None)
        self.from_pixels = kwargs.get("from_pixels", False)
        self.render_kwargs = kwargs.get("render_kwargs", None)
        self.pixels_only = kwargs.get("pixels_only", False)
        self.requires_grad = kwargs.get("requires_grad", False)
        self.camera_id = kwargs.get("camera_id", 0)

        return self.env

    def _make_state_spec(self, env: mjlab.envs.ManagerBasedRlEnv) -> TensorSpec:
        state = env.reset()
        state_dict = _observation_to_tensordict(state, self.device, batch_size=())
        state_spec = _extract_spec(state_dict).expand(self.batch_size)
        return state_spec

    def _make_specs(self, env: mjlab.envs.ManagerBasedRlEnv) -> None:
        self.action_spec = Bounded(
            low=np.array(env.action_space.low),
            high=np.array(env.action_space.high),
            shape=torch.Size((*self.batch_size, *env.action_space.shape)),
            device=self.device,
        )
        self.reward_spec = Unbounded(
            shape=torch.Size((*self.batch_size, 1)),
            device=self.device,
        )
        self.observation_spec = Composite(
            observation=Unbounded(
                shape=torch.Size((*self.batch_size, *env.observation_space.shape)),
                device=self.device,
            ),
            shape=self.batch_size,
        )
        state_spec = self._make_state_spec(env)
        self.state_spec["state"] = state_spec
        self.observation_spec["state"] = state_spec.clone()

    def _make_state_example(self):
        state = self.env.reset()
        state_dict = _observation_to_tensordict(state, self.device, batch_size=())
        state_spec = self._make_state_spec(self.env)
        state_example = state_spec.expand(self.batch_size)
        return state_example

    def _init_env(self) -> int | None:
        self._key = None

    def _set_seed(self, seed: int | None) -> None:
        if seed is None:
            raise Exception("?")
        self._key = torch.Generator(device=self.device).manual_seed(seed)

    def _reset(
        self, tensordict: TensorDictBase | None = None, **kwargs
    ) -> TensorDictBase:
        pass
