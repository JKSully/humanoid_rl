import argparse
import time
from functools import partial

import torch
import torch.nn as nn
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from tensordict.nn import TensorDictModule
from torchrl.collectors import Collector, MultiAsyncCollector
from torchrl.data import (
    LazyTensorStorage,
    ReplayBuffer,
    SamplerWithoutReplacement,
)
from torchrl.envs import TransformedEnv
from torchrl.envs.transforms import (
    Compose,
    ObservationNorm,
    RewardSum,
    StepCounter,
    Transform,
)
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import (
    MLP,
    NormalParamExtractor,
    ProbabilisticActor,
    TanhNormal,
    ValueOperator,
)
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from torchrl.record import VideoRecorder
from torchrl.record.loggers.wandb import Logger, WandbLogger

from humanoid_rl.env import MjlabGymEnv, MjlabViewerTransform
from humanoid_rl.utils import logger as hlogger

OBS_NORM_INDEX = 1


class NanTransform(Transform):
    in_keys = ["actor"]
    out_keys = ["actor"]

    def _apply_transform(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6)


def _make_env(
    env_name: str, num_envs: int, device: torch.device, obs_norm_td=None
) -> TransformedEnv:
    actor = MjlabGymEnv(task=env_name, num_envs=num_envs, device=device)
    env = TransformedEnv(
        actor,
        Compose(
            [
                NanTransform(),
                ObservationNorm(in_keys=["actor"], standard_normal=True),
                StepCounter(max_steps=1_000),
                RewardSum(),
            ]
        ),
    )
    if obs_norm_td is not None:
        env.transform[OBS_NORM_INDEX].loc = obs_norm_td["loc"].to(device).clone()
        env.transform[OBS_NORM_INDEX].scale = obs_norm_td["scale"].to(device).clone()
    return env


def _init_obs_norm_stats(env, num_iter):
    hlogger.info(
        f"  ObservationNorm: computing stats ({num_iter} rollouts, {env.batch_size[0]} envs)..."
    )
    t_init = time.perf_counter()
    env.transform[OBS_NORM_INDEX].init_stats(num_iter, reduce_dim=(0, 1), cat_dim=0)
    obs_norm = env.transform[OBS_NORM_INDEX]
    elapsed = time.perf_counter() - t_init
    hlogger.info(
        f"  ObservationNorm: done in {elapsed:.1f}s"
        f"  loc=[{obs_norm.loc.min():.2f}, {obs_norm.loc.max():.2f}]"
        f"  scale=[{obs_norm.scale.min():.2f}, {obs_norm.scale.max():.2f}]"
    )
    return obs_norm.state_dict()


def _make_eval_env(
    env_name: str,
    device: torch.device,
    logger: Logger,
    obs_norm_td=None,
) -> TransformedEnv:
    env_base = MjlabGymEnv(task=env_name, num_envs=1, device=device)
    obs_norm = ObservationNorm(in_keys=["actor"], standard_normal=True)

    if obs_norm_td is not None:
        obs_norm.loc = obs_norm_td["loc"].to(device).clone()
        obs_norm.scale = obs_norm_td["scale"].to(device).clone()

    env = TransformedEnv(
        env_base,
        Compose(
            [
                NanTransform(),
                obs_norm,
                StepCounter(max_steps=1_000),
                RewardSum(),
            ]
        ),
    )
    return env


def _make_actor(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    hidden_dim: int = 255,
    num_layers: int = 4,
):
    net = nn.Sequential(
        MLP(
            in_features=obs_dim,
            out_features=2 * act_dim,
            num_cells=[hidden_dim] * num_layers,
            activation_class=nn.Tanh,
            device=device,
        ),
        NormalParamExtractor(),
    )
    module = TensorDictModule(net, in_keys=["actor"], out_keys=["loc", "scale"])
    return ProbabilisticActor(
        module=module,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,
        return_log_prob=True,
    )


def _make_critic(
    obs_dim: int,
    device: torch.device,
    hidden_dim: int = 255,
    num_layers: int = 4,
):
    """MLP state-value function."""
    net = MLP(
        in_features=obs_dim,
        out_features=1,
        num_cells=[hidden_dim] * num_layers,
        activation_class=nn.Tanh,
        device=device,
    )
    return ValueOperator(net, in_keys=["actor"])


def _parse_device_list(spec):
    return [item.strip() for item in spec.split(",") if item.strip()]


def _resolve_collector_mode(mode):
    if mode == "multiasync":
        return "semi-async"
    return mode


def _linear_schedule(start, end, step, duration):
    if end is None or duration is None or duration <= 0:
        return start
    frac = min(max(step / duration, 0.0), 1.0)
    return start + frac * (end - start)


def _run_eval(
    eval_env,
    actor: nn.Module,
    global_step: int,
    logger: WandbLogger,
    max_steps=200,
):
    """Run one eval episode, log reward and dump video (if recording)."""
    actor.eval()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        rollout = eval_env.rollout(
            max_steps=max_steps,
            policy=actor,
            auto_reset=True,
            break_when_any_done=True,
        )

    actor.train()

    ep_reward = rollout["next", "episode_reward"][:, -1].mean().item()
    log_dict = {
        "eval/episode_reward": ep_reward,
        # step_count is integer dtype; cast to float before computing mean()
        "eval/mean_step": rollout["next", "step_count"].float().mean().item(),
        "global_step": global_step,
    }
    for t in eval_env.transform:
        if isinstance(t, VideoRecorder) and t.obs:
            try:
                t.iter = global_step
                t.dump()
            except Exception:
                pass
    logger.experiment.log(log_dict)
    return ep_reward


def _collect_eval_result(eval_env, actor: nn.Module, global_step: int, max_steps=1000):
    actor.eval()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        rollout = eval_env.rollout(
            max_steps=max_steps,
            policy=actor,
            auto_reset=True,
            break_when_any_done=True,
        )
    actor.train()

    result = {
        "eval/episode_reward": rollout["next", "episode_reward"][:, -1].mean().item(),
        "eval/mean_step_reward": rollout["next", "reward"].mean().item(),
        "global_step": global_step,
    }

    for t in eval_env.transform:
        if isinstance(t, VideoRecorder) and t.obs:
            try:
                t.iter = global_step
                t.dump()
            except Exception:
                pass
            break

    return result


def _log_eval_result(logger, result):
    logger.experiment.log(result)
    return result["eval/episode_reward"]


# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------


def _train_ppo(args):
    """On-policy PPO training loop using TorchRL collector + replay buffer."""

    env_device = args.device
    train_device = args.device or env_device
    collector_mode = _resolve_collector_mode(args.collector_mode)
    _viewer_classes = {"viser": ViserPlayViewer, "native": NativeMujocoViewer}

    init_env = _make_env(args.env, args.num_envs, env_device)
    obs_norm_td = _init_obs_norm_stats(init_env, 50)
    init_env.close()

    train_env = _make_env(args.env, args.num_envs, train_device, obs_norm_td)
    if args.viewer is not None:
        viewer = MjlabViewerTransform(viewer_class=_viewer_classes[args.viewer])
        train_env.append_transform(viewer)

    obs_dim = train_env.observation_spec["actor"].shape[-1]
    act_dim = train_env.action_spec.shape[-1]

    logger = WandbLogger(
        exp_name=f"{args.env}_ppo", project=args.wandb_project, config=vars(args)
    )
    logger.experiment.define_metric("global_step")
    for metric in (
        "reward/*",
        "loss/*",
        "perf/*",
        "eval/*",
        "inference/*",
        "training/*",
    ):
        logger.experiment.define_metric(metric, step_metric="global_step")
    # Share obs normalization stats from the eager bootstrap to eval env.
    hlogger.info(f"  Train ObservationNorm state_dict keys={list(obs_norm_td.keys())}")
    for k, v in obs_norm_td.items():
        hlogger.info(f"    {k}: shape={v.shape} dtype={v.dtype} device={v.device}")

    actor = _make_actor(obs_dim, act_dim, train_device, hidden_dim=args.hidden_dim)
    critic = _make_critic(
        obs_dim, train_device, hidden_dim=args.hidden_dim, num_layers=args.num_layers
    )

    eval_device = args.eval_device or train_device
    eval_env = _make_eval_env(args.env, eval_device, logger, obs_norm_td)

    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=critic,
        clip_epsilon=0.2,
        entropy_bonus=True,
        entropy_coeff=0.01,
        critic_coeff=0.5,
        normalize_advantage=True,
    )

    advantage_module = GAE(
        gamma=args.gamma,
        lmbda=args.gae_lambda,
        value_network=critic,
    )

    optim = torch.optim.Adam(loss_module.parameters(), lr=args.lr, eps=1e-5)

    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=args.frames_per_batch, device=train_device),
        sampler=SamplerWithoutReplacement(),
        batch_size=args.mini_batch_size,
    )

    # --- Collector ---
    # Env runs on env_device; collected data is stored on train_device.
    if collector_mode == "sync":
        collector = Collector(
            train_env,
            actor,
            frames_per_batch=args.frames_per_batch,
            total_frames=args.total_frames,
            device=env_device,
            storing_device=train_device,
        )
    elif collector_mode == "semi-async":
        if not args.collector_devices:
            raise ValueError(
                "--collector_devices is required for --collector_mode semi-async"
            )
        collector_devices = _parse_device_list(args.collector_devices)
        num_workers = len(collector_devices)
        if args.num_envs % num_workers:
            raise ValueError(
                "num_envs must be divisible by the number of collector devices"
            )
        if args.frames_per_batch % num_workers:
            raise ValueError(
                "frames_per_batch must be divisible by the number of collector devices"
            )

        num_envs_per_worker = args.num_envs // num_workers
        frames_per_batch_per_worker = args.frames_per_batch // num_workers
        env_fns = [
            partial(
                _make_env,
                args.env,
                num_envs_per_worker,
                device,
                obs_norm_td=obs_norm_td,
            )
            for device in collector_devices
        ]
        collector = MultiAsyncCollector(
            env_fns,
            actor,
            frames_per_batch=[frames_per_batch_per_worker] * num_workers,
            total_frames=args.total_frames,
            storing_device=train_device,
            env_device=collector_devices,
            policy_device=collector_devices,
            update_at_each_batch=False,
            cat_results="stack",
        )
    elif collector_mode == "full-async":
        raise NotImplementedError("full-async collector mode is not implemented yet")
    else:
        raise ValueError(f"Unknown collector_mode: {args.collector_mode}")

    hlogger.info(
        f"PPO [{args.env}] obs={obs_dim} act={act_dim}\n"
        f"  env_device={env_device} train_device={train_device}\n"
        f"  num_envs={args.num_envs} frames_per_batch={args.frames_per_batch} "
        f"total_frames={args.total_frames}\n"
        f"  collector_mode={collector_mode}"
        f"{f' collector_devices={args.collector_devices}' if args.collector_devices else ''}\n"
        f"  gamma={args.gamma} gae_lambda={args.gae_lambda} "
        f"clip={args.clip_epsilon} epochs={args.num_epochs}"
    )

    t0 = time.perf_counter()
    best_reward = float("-inf")
    collected_frames = 0
    prev_iter_end = t0

    for iteration, batch in enumerate(collector):
        iter_start = time.perf_counter()
        collection_time = iter_start - prev_iter_end
        batch_frames = batch.numel()
        collected_frames += batch_frames

        current_lr = _linear_schedule(
            args.lr,
            args.lr_final,
            collected_frames,
            args.lr_anneal_frames,
        )
        for group in optim.param_groups:
            group["lr"] = current_lr

        current_entropy_coeff = _linear_schedule(
            args.entropy_coeff,
            args.entropy_coeff_final,
            collected_frames,
            args.entropy_anneal_frames,
        )
        loss_module.entropy_coeff.copy_(
            torch.as_tensor(
                current_entropy_coeff,
                device=loss_module.entropy_coeff.device,
                dtype=loss_module.entropy_coeff.dtype,
            )
        )

        # --- GAE ---
        train_start = time.perf_counter()
        # --- PPO epochs ---
        sgd_steps = 0
        for _ in range(args.num_epochs):
            with torch.no_grad():
                advantage_module(batch)
            replay_buffer.empty()
            replay_buffer.extend(batch.reshape(-1))
            for mb in replay_buffer:
                loss_vals = loss_module(mb)
                total_loss = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                optim.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    loss_module.parameters(),
                    args.max_grad_norm,
                )
                optim.step()
                sgd_steps += 1
        train_time = time.perf_counter() - train_start
        collector.update_policy_weights_()

        # --- Logging ---
        ep_done = batch["next", "done"].squeeze(-1)
        ep_rews = batch["next", "episode_reward"][ep_done]
        mean_ep = ep_rews.mean().item() if ep_rews.numel() > 0 else float("nan")
        if mean_ep == mean_ep:  # not nan
            best_reward = max(best_reward, mean_ep)

        eval_time = 0.0
        should_eval = (iteration + 1) % args.eval_interval == 0 or iteration == 0
        if should_eval:
            eval_start = time.perf_counter()
            eval_r = _run_eval(eval_env, actor, collected_frames, logger)
            eval_time = time.perf_counter() - eval_start
            hlogger.info(f"    [EVAL] ep_reward={eval_r:.1f}")

        iter_end = time.perf_counter()
        iter_time = iter_end - iter_start
        total_elapsed = iter_end - t0
        prev_iter_end = iter_end

        logger.experiment.log(
            {
                "reward/episode_reward": mean_ep,
                "reward/best_episode_reward": best_reward,
                "reward/mean_step_reward": batch["next", "reward"].mean().item(),
                "loss/objective": loss_vals["loss_objective"].item(),
                "loss/critic": loss_vals["loss_critic"].item(),
                "loss/entropy": loss_vals["loss_entropy"].item(),
                "perf/fps": collected_frames / total_elapsed,
                "perf/iter_time_s": iter_time,
                "perf/collection_frac": collection_time / iter_time
                if iter_time > 0
                else 0.0,
                "perf/training_frac": train_time / iter_time if iter_time > 0 else 0.0,
                "perf/eval_frac": eval_time / iter_time if iter_time > 0 else 0.0,
                "inference/time_s": collection_time,
                "inference/fps": batch_frames / collection_time
                if collection_time > 0
                else 0.0,
                "training/time_s": train_time,
                "training/sgd_steps": sgd_steps,
                "training/sgd_steps_per_s": sgd_steps / train_time
                if train_time > 0
                else 0.0,
                "training/frames_per_s_equiv": batch_frames / train_time
                if train_time > 0
                else 0.0,
                "training/lr": current_lr,
                "training/entropy_coeff": current_entropy_coeff,
                "eval/time_s": eval_time,
                "global_step": collected_frames,
            }
        )

        if (iteration + 1) % args.log_interval == 0 or iteration == 0:
            fps = collected_frames / total_elapsed
            hlogger.info(
                f"  iter {iteration + 1} | frames={collected_frames} | "
                f"ep_reward={mean_ep:.1f} | best={best_reward:.1f} | "
                f"fps={fps:.0f} | lr={current_lr:.2e} | ent={current_entropy_coeff:.3g} | "
                f"collect={collection_time:.2f}s | train={train_time:.2f}s"
            )

    elapsed = time.perf_counter() - t0
    if eval_env is not None:
        eval_env.close()
    train_env.close()
    collector.shutdown()
    hlogger.info(
        f"Done. {collected_frames} frames in {elapsed:.0f}s. Best ep reward: {best_reward:.1f}",
    )


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


def train_ppo():
    p = argparse.ArgumentParser(description="PPO for mjlab x torchrl")

    # Env
    p.add_argument(
        "--env",
        type=str,
        default="Mjlab-Cartpole-Balance",
        choices=list(MjlabGymEnv.available_envs),
    )
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--frame_skip", type=int, default=5)
    p.add_argument("--viewer", type=str, choices=["viser", "native"], default=None)

    # Collection
    p.add_argument("--frames_per_batch", type=int, default=65536)
    p.add_argument("--total_frames", type=int, default=10_000_000)

    # PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_final", type=float, default=None)
    p.add_argument("--lr_anneal_frames", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_epsilon", type=float, default=0.2)
    p.add_argument("--entropy_coeff", type=float, default=0.01)
    p.add_argument("--entropy_coeff_final", type=float, default=None)
    p.add_argument("--entropy_anneal_frames", type=int, default=None)
    p.add_argument("--critic_coeff", type=float, default=0.5)
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--mini_batch_size", type=int, default=4096)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)

    # Logging
    p.add_argument("--log_interval", type=int, default=5)
    p.add_argument("--eval_interval", type=int, default=20)
    p.add_argument("--wandb_project", type=str, default="mujoco-torch-zoo")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device", type=str, default=None, help="Env/collection device (default: cuda)"
    )
    p.add_argument(
        "--train_device",
        type=str,
        default=None,
        help="Training device (default: same as --device)",
    )
    p.add_argument(
        "--eval_device",
        type=str,
        default=None,
        help="Evaluation device (default: same as --train_device)",
    )
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument(
        "--collector_mode",
        choices=["sync", "semi-async", "full-async", "multiasync"],
        default="sync",
    )
    p.add_argument("--collector_devices", type=str, default=None)
    p.add_argument("--async_eval", action="store_true", default=False)
    p.add_argument(
        "--compile_mode",
        type=str,
        default=None,
        help="torch.compile mode (e.g. 'reduce-overhead', 'max-autotune')",
    )

    args = p.parse_args()
    torch.manual_seed(args.seed)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    _train_ppo(args)
