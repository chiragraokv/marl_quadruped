"""Batched episode bookkeeping for the acrobatics rewards."""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_conjugate, quat_mul


def sagittal_increment(previous, current):
  """Return the signed backward twist, invariant to quaternion sign flips."""
  relative = quat_mul(quat_conjugate(previous), current)
  relative = torch.where(relative[:, :1] < 0, -relative, relative)
  return -2 * torch.atan2(relative[:, 2], relative[:, 0])


def foot_load(env):
  contact = env.scene["feet"].data
  total = contact.force.norm(dim=-1).sum(dim=-1)
  count = (contact.found > 0).sum(dim=-1)
  return total, total / count.clamp_min(1)


def in_flight(total):
  return total <= 1e-3


class EpisodeState:
  def __init__(self, env):
    self.env = env
    self.robot = env.scene["robot"]
    zero = torch.zeros(env.num_envs, device=env.device)
    self.origin = zero[:, None].repeat(1, 3)
    self.heading = zero[:, None].repeat(1, 2)
    self.previous_quat = zero[:, None].repeat(1, 4)
    self.previous_torque = zero[:, None].repeat(1, 6)
    self.pending = torch.ones_like(zero, dtype=torch.bool)
    self.grounded = torch.zeros_like(self.pending)
    self.airborne = torch.zeros_like(self.pending)
    for name in (
      "height",
      "pitch",
      "distance",
      "peak_height",
      "peak_distance",
      "peak_pitch",
      "rotation",
      "peak_rotation",
      "force",
      "torque_delta",
      "energy",
      "launch_x",
      "launch_h",
      "jump_peak_h",
      "jump_peak_x",
      "score",
      "score_sum",
      "score_log_sum",
      "best_score",
      "jump_count",
      "good_jumps",
    ):
      setattr(self, name, zero.clone())
    self.last_step = -1

  def reset(self, ids):
    self.pending[ids] = True
    self.grounded[ids] = False
    self.airborne[ids] = False
    self.previous_torque[ids] = 0
    for name in (
      "peak_distance",
      "peak_pitch",
      "rotation",
      "peak_rotation",
      "energy",
      "score",
      "score_sum",
      "score_log_sum",
      "best_score",
      "jump_count",
      "good_jumps",
    ):
      getattr(self, name)[ids] = 0

  def begin_step(self):
    data = self.robot.data
    mask = self.pending
    pose = data.root_link_pose_w
    forward = matrix_from_quat(pose[:, 3:])[:, :2, 0]
    heading = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    self.origin[:] = torch.where(mask[:, None], pose[:, :3], self.origin)
    self.heading[:] = torch.where(mask[:, None], heading, self.heading)
    self.previous_quat[:] = torch.where(mask[:, None], pose[:, 3:], self.previous_quat)
    self.peak_height[:] = torch.where(mask, pose[:, 2], self.peak_height)
    self.distance[:] = torch.where(mask, 0, self.distance)
    self.height_before_step = pose[:, 2].clone()
    self.pending[:] = False

  def update(self, action):
    env = self.env
    if self.last_step == env.common_step_counter:
      return
    self.last_step = env.common_step_counter
    data = self.robot.data
    pose = data.root_link_pose_w
    quat = pose[:, 3:]
    self.pitch = (-matrix_from_quat(quat)[:, 2, 0]).clamp(-1, 1).asin()
    self.height = pose[:, 2].clone()
    x = ((pose[:, :2] - self.origin[:, :2]) * self.heading).sum(dim=-1)
    distance = x.abs() if action.cfg.motion == "in_place" else x
    self.peak_height = torch.maximum(self.height, self.peak_height)
    self.peak_distance = torch.maximum(distance, self.peak_distance)
    self.peak_pitch = torch.maximum(self.pitch.abs(), self.peak_pitch)
    if action.cfg.motion == "flip":
      self.rotation += sagittal_increment(self.previous_quat, quat)
      self.peak_rotation = torch.maximum(self.rotation, self.peak_rotation)
      self.previous_quat[:] = quat

    total, self.force = foot_load(env)
    torque = data.actuator_force[:, action.motor_ids]
    paired = action.pair(torque)
    self.torque_delta = (paired - self.previous_torque).norm(dim=-1)
    self.previous_torque[:] = paired
    if action.cfg.motion == "pronk":
      self.energy += (torque * data.joint_vel[:, action.joint_ids]).abs().sum(
        dim=-1
      ) * env.step_dt
      self.update_jumps(total, x, pose[:, 2])
    self.distance = distance

  def update_jumps(self, total, x, height):
    flight = in_flight(total)
    takeoff = self.grounded & flight & ~self.airborne
    touchdown = self.airborne & ~flight
    self.launch_h = torch.where(takeoff, self.height_before_step, self.launch_h)
    self.launch_x = torch.where(takeoff, self.distance, self.launch_x)
    self.jump_peak_h = torch.where(
      takeoff, height, torch.maximum(self.jump_peak_h, height)
    )
    self.jump_peak_x = torch.where(takeoff, x, torch.maximum(self.jump_peak_x, x))
    rise = ((self.jump_peak_h - self.launch_h) / 0.45).clamp(0, 1)
    travel = ((self.jump_peak_x - self.launch_x) / 0.6).clamp(0, 1)
    self.score = torch.where(touchdown, 0.3 * rise + 0.7 * travel, 0)
    self.score_sum += self.score
    self.score_log_sum += self.score * self.score.clamp_min(1e-12).log()
    self.best_score = torch.maximum(self.best_score, self.score)
    self.jump_count += touchdown
    self.good_jumps += self.score > 0.7
    self.airborne = flight & (self.airborne | takeoff)
    self.grounded |= ~flight

  @property
  def mean(self):
    return self.score_sum / self.jump_count.clamp_min(1)

  @property
  def entropy(self):
    safe_sum = self.score_sum.clamp_min(1e-12)
    return torch.where(
      self.score_sum > 0,
      (safe_sum.log() - self.score_log_sum / safe_sum).clamp_min(0),
      0,
    )
