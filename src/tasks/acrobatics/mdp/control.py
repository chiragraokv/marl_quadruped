"""Symmetric Go2 position control and the phase-aware affine teacher."""

from dataclasses import dataclass
from typing import Literal

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from .state import EpisodeState, foot_load, in_flight

Motion = Literal["in_place", "forward", "pronk", "flip"]
Stage = Literal["ars", "imitation", "refinement"]
LEGS = ("RR", "RL", "FR", "FL")
JOINT_TYPES = ("calf", "thigh", "hip")


@dataclass(kw_only=True)
class AcrobatActionCfg(ActionTermCfg):
  motion: Motion = "in_place"
  stage: Stage = "refinement"
  observation_noise: float = 0.0
  teacher_checkpoint: str = ""
  filter_alpha: float = 0.25
  landing_gain: float = 0.5

  def build(self, env):
    return AcrobatAction(self, env)


class AcrobatAction(ActionTerm):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.cfg = cfg
    robot = self._entity
    names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in JOINT_TYPES]
    self.joint_ids = [robot.joint_names.index(name) for name in names]
    self.motor_ids = [robot.actuator_names.index(name) for name in names]
    self.signs = torch.tensor([[[1, 1, 1], [1, 1, -1]]], device=env.device)
    limits = robot.data.joint_pos_limits[:, self.joint_ids].reshape(-1, 2, 2, 3, 2)
    mirrored = limits * self.signs[..., None]
    low = mirrored.amin(dim=-1).amax(dim=2).flatten(1)
    high = mirrored.amax(dim=-1).amin(dim=2).flatten(1)
    self.midpoint = (high + low) / 2
    self.radius = (high - low) / 2
    self.home = self.pair(robot.data.default_joint_pos[:, self.joint_ids])
    self.home_action = ((self.home - self.midpoint) / self.radius).clamp(-1, 1)
    self.kp = torch.tensor([40, 20, 20] * 4, device=env.device)
    self.kd = torch.tensor([2, 1, 1] * 4, device=env.device)
    self._raw = torch.zeros_like(self.home)
    self.target = self.expand(self.home)
    self.gain = torch.ones_like(self.home[:, :1])
    self.teacher_action = self.home_action.clone()
    self.filtered = self.home_action.clone()
    self.teacher_grounded = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self.teacher_airborne = torch.zeros_like(self.teacher_grounded)
    self.teacher_landing = torch.zeros_like(self.teacher_grounded)
    self.coefficients = None
    self.state = EpisodeState(env)

  @property
  def action_dim(self):
    return 6

  @property
  def raw_action(self):
    return self._raw

  def pair(self, values):
    return (values.reshape(-1, 2, 2, 3) * self.signs).mean(dim=2).flatten(1)

  def expand(self, values):
    return (values.reshape(-1, 2, 1, 3) * self.signs).flatten(1)

  def features(self, noise=0.0):
    data = self._entity.data
    pitch = (-matrix_from_quat(data.root_link_quat_w)[:, 2, 0]).clamp(-1, 1).asin()
    obs = torch.cat(
      (
        data.root_link_pos_w[:, 2:3],
        data.root_link_lin_vel_w[:, 2:3],
        pitch[:, None],
        self.pair(data.joint_pos[:, self.joint_ids]),
        self.pair(data.joint_vel[:, self.joint_ids]),
      ),
      dim=1,
    )
    if noise:
      obs += noise * torch.randn_like(obs)
    return obs

  def teacher(self, proposal):
    total, _ = foot_load(self._env)
    flight = in_flight(total)
    descending = self._entity.data.root_link_lin_vel_w[:, 2] < 0
    touchdown = self.teacher_airborne & ~flight & descending
    self.teacher_landing = (self.teacher_landing | touchdown) & ~flight & descending
    self.teacher_airborne = flight & (self.teacher_grounded | self.teacher_airborne)
    self.teacher_grounded |= ~flight
    home = flight | self.teacher_landing
    self.filtered = torch.where(
      home[:, None],
      self.home_action,
      self.filtered.lerp(proposal.clamp(-1, 1), self.cfg.filter_alpha),
    )
    return self.filtered

  def process_actions(self, actions):
    self.state.begin_step()
    self._raw[:] = actions.clamp(-1, 1)
    target = self._raw
    self.gain.fill_(1)
    if self.cfg.stage == "ars":
      target = self.teacher(self._raw)
      self.gain[:] = torch.where(
        self.teacher_landing[:, None], self.cfg.landing_gain, 1.0
      )
    elif self.cfg.stage == "imitation" and self.coefficients is not None:
      obs = self.features()
      proposal = obs @ self.coefficients[:, :15].T + self.coefficients[:, 15]
      self.teacher_action[:] = self.teacher(proposal)
    self.target[:] = self.expand(self.midpoint + self.radius * target)

  def apply_actions(self):
    data = self._entity.data
    q = data.joint_pos[:, self.joint_ids]
    qdot = data.joint_vel[:, self.joint_ids]
    effort = self.gain * (self.kp * (self.target - q) - self.kd * qdot)
    self._entity.set_joint_effort_target(effort, joint_ids=self.joint_ids)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.state.reset(ids)
    self._raw[ids] = 0
    self.filtered[ids] = self.home_action[ids]
    self.teacher_action[ids] = self.home_action[ids]
    self.teacher_grounded[ids] = False
    self.teacher_airborne[ids] = False
    self.teacher_landing[ids] = False


def control(env) -> AcrobatAction:
  return env.action_manager.get_term("acrobat")


def actor_observation(env, noisy: bool):
  action = control(env)
  total, _ = foot_load(env)
  features = action.features(action.cfg.observation_noise if noisy else 0.0)
  return torch.cat((features, in_flight(total)[:, None]), dim=-1)
