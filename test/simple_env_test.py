import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_runner_cls

from humanoid_rl.env import MjlabGymEnv, MjlabWrapper


def create_env(task_id: str, device: str) -> MjlabGymEnv:
    env = MjlabGymEnv(task_id, num_envs=1, device=device)
    return env


def main():
    import mjlab.tasks

    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=True,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )

    env = create_env(chosen_task, device="cuda:0")
    assert env is not None

    td = env.reset()
    print(td.keys())


if __name__ == "__main__":
    main()
