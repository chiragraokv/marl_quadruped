"""PPO settings and checkpoint transitions for Go2 acrobatics."""

from pathlib import Path

import torch
from mjlab.rl import (
  MjlabOnPolicyRunner,
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from .mdp.control import control


def make_runner_cfg():
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="tanh",
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(hidden_dims=(64, 64), activation="tanh"),
    algorithm=RslRlPpoAlgorithmCfg(
      learning_rate=2e-4,
      schedule="fixed",
      gamma=0.999,
      clip_param=0.14,
      num_mini_batches=4,
    ),
    experiment_name="go2_acrobatics",
    logger="tensorboard",
    upload_model=False,
    num_steps_per_env=16,
    clip_actions=1.0,
  )


class AcrobatRunner(MjlabOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    self.action = control(env.unwrapped)
    self.playing = log_dir is None
    self.loaded = False
    super().__init__(env, train_cfg, log_dir, device)

  def learn(self, num_learning_iterations, init_at_random_ep_len=False):
    action = self.action
    if action.cfg.stage == "ars":
      raise ValueError("Train the ARS stage with python -m src.tasks.acrobatics.ars.")
    if action.cfg.stage == "refinement" and not self.loaded:
      raise ValueError("Refinement requires an imitation or refinement checkpoint.")
    if action.cfg.stage == "imitation" and action.coefficients is None:
      if not action.cfg.teacher_checkpoint:
        raise ValueError("Imitation requires --env.actions.acrobat.teacher-checkpoint.")
      checkpoint = torch.load(
        Path(action.cfg.teacher_checkpoint).expanduser(),
        map_location=self.device,
        weights_only=True,
      )
      if checkpoint["stage"] != "ars" or checkpoint["motion"] != action.cfg.motion:
        raise ValueError("Select an ARS teacher checkpoint for the selected motion.")
      self.restore_teacher(checkpoint)
    # Randomized episode clocks would cut off jump sequences before their time limit.
    super().learn(num_learning_iterations, init_at_random_ep_len=False)

  def restore_teacher(self, metadata):
    self.action.coefficients = metadata["coefficients"].to(self.device)
    self.action.cfg.filter_alpha = metadata["filter_alpha"]
    self.action.cfg.landing_gain = metadata["landing_gain"]

  def save(self, path, infos=None):
    cfg = self.action.cfg
    metadata = {"motion": cfg.motion, "stage": cfg.stage}
    if cfg.stage == "imitation":
      metadata.update(
        coefficients=self.action.coefficients.detach().cpu(),
        filter_alpha=cfg.filter_alpha,
        landing_gain=cfg.landing_gain,
      )
    super().save(path, {**(infos or {}), "acrobatics": metadata})

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    checkpoint = torch.load(
      path, map_location=map_location or self.device, weights_only=True
    )
    infos = checkpoint.get("infos") or {}
    metadata = infos.get("acrobatics")
    if metadata is None:
      raise ValueError("Expected a Go2 Acrobatics PPO checkpoint.")
    cfg = self.action.cfg
    if self.playing:
      cfg.motion = metadata["motion"]
      cfg.stage = metadata["stage"]
    elif metadata["motion"] != cfg.motion:
      raise ValueError("Checkpoint motion must match the selected motion.")
    elif metadata["stage"] != cfg.stage:
      if metadata["stage"] != "imitation" or cfg.stage != "refinement":
        raise ValueError(
          "PPO can resume the same stage or refine an imitation checkpoint."
        )
      # Begin a new optimization stage from the learned network weights.
      load_cfg = {"actor": True, "critic": True}
    if cfg.stage == "imitation":
      self.restore_teacher(metadata)
    if self.alg.load(checkpoint, load_cfg, strict):
      self.current_learning_iteration = checkpoint["iter"]
    if "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]
    self.loaded = True
    return infos
