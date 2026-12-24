"""Motion rewards and failure-first termination."""

import math

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from .control import control


def failure(env):
  robot = env.scene["robot"].data
  failed = robot.root_link_pos_w[:, 2] < 0.1
  for sensor in ("knees", "self_contact"):
    failed |= (env.scene[sensor].data.found > 0).any(dim=-1)
  if control(env).cfg.motion != "flip":
    failed |= matrix_from_quat(robot.root_link_quat_w)[:, 2, 2] < 0.85
  return failed


def timeout(env):
  return (
    env.episode_length_buf >= env.max_episode_length
  ) & ~env.termination_manager.get_term("failure")


def kernel(scale, rate, value):
  return scale * torch.exp(-rate * value.abs())


def terminal_return(state, motion, failed, ok, elapsed):
  h, d, pitch = state.peak_height, state.peak_distance, state.peak_pitch
  if motion == "flip":
    rotation = (state.peak_rotation / math.tau).clamp(0, 1)
    value = 0.4 * h + 0.4 * rotation + h * rotation + 0.2 * ok
  elif motion == "pronk":
    mean = state.mean
    value = (
      0.8
      * mean
      * (kernel(0.15, 0.0225, pitch) + 0.4 * elapsed + 0.2 * state.entropy + 0.25)
    )
    value += 0.2 * state.best_score + 0.1 * state.good_jumps + 0.2 * mean * ok
  elif motion == "in_place":
    hn = ((h - state.origin[:, 2]) / 0.9).clamp(0, 1)
    dn = d.clamp(0, 1)
    value = hn * (kernel(0.3, 0.0225, pitch) + kernel(0.05, 0.05, dn) + 0.7)
    value += 0.1 * hn * ok - (0.08 + 0.064 * hn) * failed
  else:
    hn = ((h - state.origin[:, 2]) / 0.3).clamp(0, 1)
    dn = (d / 1.3).clamp(0, 1)
    value = hn * (kernel(0.25, 0.0225, pitch) + 0.5 * dn + 0.25)
    value += 0.1 * (hn + dn) * ok - (0.08 + 0.096 * (hn + dn)) * failed
  return value * (failed | ok)


def refinement_return(state, motion, failed, ok, torque_rate, entropy_rate):
  h, f = state.height, state.force
  forward = motion in ("forward", "pronk")
  max_height = 1.1 if forward else 1.3
  value = (0.0065 if forward else 0.01) * h * ((h >= 0.29) & (h <= max_height))
  value -= (0.00012 if forward else 0.00015) * f * (f >= 800)
  value += kernel(0.003, torque_rate, state.torque_delta)

  if motion == "flip":
    rotation = (state.peak_rotation / math.tau).clamp(0, 1)
    return (
      value
      + 0.014 * state.rotation * (h > 0.5)
      + 0.2 * state.peak_height * rotation * ok
    )

  value += kernel(0.0042, 26, state.pitch)
  if forward:
    value += (
      0.0152 * state.distance + 0.025 * (state.peak_height + state.peak_distance) * ok
    )
  else:
    value += kernel(0.00065, 40, state.distance) - 0.25 * state.peak_height * failed
  if motion == "pronk":
    value += kernel(0.0035, 0.01, state.energy)
    value += (
      0.2
      * state.mean
      * (kernel(0.35, entropy_rate, state.entropy) + 0.65)
      * (state.score > 0.8)
    )
  return value


def reward(
  env,
  imitation_scale: float,
  imitation_rate: float,
  torque_rate: float,
  entropy_rate: float,
):
  action = control(env)
  if action.cfg.stage == "imitation":
    error = (action.raw_action - action.teacher_action).square().sum(dim=-1)
    return imitation_scale * torch.exp(-imitation_rate * error)

  action.state.update(action)
  failed = env.termination_manager.terminated
  ok = env.termination_manager.time_outs & ~failed
  if action.cfg.stage == "ars":
    elapsed = (env.episode_length_buf / env.max_episode_length).clamp(0, 1)
    return terminal_return(action.state, action.cfg.motion, failed, ok, elapsed)
  return refinement_return(
    action.state, action.cfg.motion, failed, ok, torque_rate, entropy_rate
  )
