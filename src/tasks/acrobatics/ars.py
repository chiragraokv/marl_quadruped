"""Train or view the affine ARS controller for one Go2 motion."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from .env_cfg import make_env_cfg
from .mdp.control import Motion, control


@dataclass
class Train:
  motion: Motion = "in_place"
  output: Path = Path("logs/go2_acrobatics/teacher.pt")
  iterations: int = 200
  directions: int = 32
  top_directions: int = 16
  step_size: float = 0.03
  exploration: float = 0.03
  observation_noise: float = 0.0
  filter_alpha: float = 0.25
  landing_gain: float = 0.5
  seed: int = 42
  device: str = "cuda:0" if torch.cuda.is_available() else "cpu"


@dataclass
class Play:
  checkpoint: Path
  viewer: Literal["viser", "native"] = "viser"
  device: str = "cuda:0" if torch.cuda.is_available() else "cpu"


def evaluate(env, candidates):
  env.reset()
  action = control(env)
  scores = torch.zeros(env.num_envs, device=env.device)
  active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  for _ in range(env.max_episode_length):
    obs = action.features(action.cfg.observation_noise)
    proposal = torch.bmm(candidates[:, :, :15], obs[:, :, None]).squeeze(-1)
    proposal += candidates[:, :, 15]
    _, reward, failed, timeout, _ = env.step(proposal)
    scores += reward * active
    active &= ~(failed | timeout)
    if not active.any():
      break
  return scores


@torch.inference_mode()
def train(args: Train):
  if not 0 < args.top_directions <= args.directions or args.iterations < 1:
    raise ValueError(
      "Require positive iterations and 1 <= top_directions <= directions."
    )
  if not 0 < args.filter_alpha <= 1 or not 0 < args.landing_gain <= 1:
    raise ValueError("Filter alpha and landing gain must be in (0, 1].")
  if args.exploration <= 0 or args.step_size <= 0 or args.observation_noise < 0:
    raise ValueError(
      "Require positive exploration and step size, and nonnegative noise."
    )

  cfg = make_env_cfg()
  cfg.seed = args.seed
  cfg.scene.num_envs = 2 * args.directions
  action_cfg = cfg.actions["acrobat"]
  action_cfg.motion = args.motion
  action_cfg.stage = "ars"
  action_cfg.observation_noise = args.observation_noise
  action_cfg.filter_alpha = args.filter_alpha
  action_cfg.landing_gain = args.landing_gain
  env = ManagerBasedRlEnv(cfg, device=args.device)
  generator = torch.Generator(device=args.device).manual_seed(args.seed)
  try:
    coefficients = torch.zeros((6, 16), device=args.device)
    coefficients[:, 15] = control(env).home_action[0]
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    best_score = None
    for iteration in range(1, args.iterations + 1):
      directions = torch.randn(
        (args.directions, 6, 16), device=args.device, generator=generator
      )
      offsets = args.exploration * directions
      candidates = torch.cat((coefficients + offsets, coefficients - offsets))
      plus, minus = evaluate(env, candidates).chunk(2)
      selected = torch.maximum(plus, minus).topk(args.top_directions).indices
      scale = (
        torch.cat((plus[selected], minus[selected])).std(unbiased=False).clamp_min(1e-8)
      )
      gradient = ((plus - minus)[selected, None, None] * directions[selected]).mean(
        dim=0
      )
      coefficients += args.step_size * gradient / scale

      # Evaluate the unperturbed policy before selecting the saved teacher.
      score = evaluate(env, coefficients.expand(env.num_envs, -1, -1)).mean().item()
      if best_score is None or score > best_score:
        best_score = score
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(
          {
            "motion": args.motion,
            "stage": "ars",
            "coefficients": coefficients.cpu(),
            "filter_alpha": args.filter_alpha,
            "landing_gain": args.landing_gain,
            "iteration": iteration,
            "mean_return": score,
          },
          temporary,
        )
        temporary.replace(output)
      print(
        f"ARS {iteration}/{args.iterations}  return {score:.4f}  best {best_score:.4f}",
        flush=True,
      )
  finally:
    env.close()


def play(args: Play):
  from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

  checkpoint = torch.load(
    args.checkpoint.expanduser(), map_location=args.device, weights_only=True
  )
  if checkpoint["stage"] != "ars":
    raise ValueError("Use scripts/play.py for PPO checkpoints.")
  cfg = make_env_cfg(play=True)
  action_cfg = cfg.actions["acrobat"]
  action_cfg.motion = checkpoint["motion"]
  action_cfg.stage = "ars"
  action_cfg.filter_alpha = checkpoint["filter_alpha"]
  action_cfg.landing_gain = checkpoint["landing_gain"]
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=args.device), clip_actions=1.0)
  coefficients = checkpoint["coefficients"]

  def policy(obs):
    return obs["actor"][:, :15] @ coefficients[:, :15].T + coefficients[:, 15]

  viewer = NativeMujocoViewer if args.viewer == "native" else ViserPlayViewer
  try:
    viewer(env, policy).run()
  finally:
    env.close()


if __name__ == "__main__":
  args = tyro.cli(Train | Play)
  if isinstance(args, Train):
    train(args)
  else:
    play(args)
