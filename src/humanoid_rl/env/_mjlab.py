from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.types import VecEnvStepReturn
from mjlab.tasks.registry import list_tasks, load_env_cfg
from torchrl.envs.libs.gym import GymLikeEnv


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
        super().__init__(
            env,
            device=device,
            categorical_action_encoding=categorical_action_encoding,
            allow_done_after_reset=allow_done_after_reset,
            convert_actions_to_numpy=convert_actions_to_numpy,
            **kwargs,
        )

    def seed(self, seed: int | None):
        self._set_seed(seed)

    def _output_transform(self, step_outputs_tuple: VecEnvStepReturn):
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

    def _build_env(self, **kwargs):
        pass

    def _check_kwargs(self, kwargs: dict):
        pass

    def _init_env(self) -> int | None:
        pass

    def _make_specs(self, env: ManagerBasedRlEnv):
        pass

    def _reset_output_transform(self, step_outputs_tuple: VecEnvStepReturn):  # type: ignore[override]
        pass

    def _set_seed(self, seed: int | None):
        pass


class MjlabGymEnv(MjlabWrapper):
    @classmethod
    def available_envs():
        return list_tasks()

    def __init__(
        self,
        task: str,
        *,
        num_envs: int,
        device: str,
        **kwargs,
    ):
        cfg = load_env_cfg(task, play=True)
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.task = task
        super().__init__(env=env, **kwargs)
