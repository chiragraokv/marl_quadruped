"""Run targeted reward checks and a CPU simulation smoke test."""

import math

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv

from .env_cfg import make_env_cfg
from .mdp.control import control
from .mdp.rewards import refinement_return, terminal_return
from .mdp.state import EpisodeState, foot_load, sagittal_increment


def check_rewards(env):
  state = EpisodeState(env)
  state.origin[:, 2] = 0.32
  state.peak_height[:] = torch.tensor([0.32, 0.62])
  failed = torch.tensor([False, False])
  ok = ~failed
  elapsed = torch.ones(2)
  assert torch.allclose(
    terminal_return(state, "forward", failed, ok, elapsed),
    torch.tensor([0.0, 0.6]),
  )
  assert terminal_return(state, "forward", ~failed, failed, elapsed)[0] == -0.08
  assert not terminal_return(state, "forward", failed, failed, elapsed).any()

  state.height[:] = torch.tensor([0.29, 1.1])
  state.force[:] = torch.tensor([799.99, 800.0])
  result = refinement_return(state, "forward", failed, failed, 0.1, 1 / 0.3)
  assert torch.allclose(
    result,
    torch.tensor(
      [
        0.0065 * 0.29 + 0.003 + 0.0042,
        0.0065 * 1.10 + 0.003 + 0.0042 - 0.00012 * 800,
      ]
    ),
  )

  state.grounded[:] = True
  state.height_before_step = torch.full((2,), 0.30)
  state.update_jumps(torch.zeros(2), torch.zeros(2), torch.full((2,), 0.60))
  state.update_jumps(torch.zeros(2), torch.full((2,), 0.75), torch.full((2,), 0.85))
  state.update_jumps(torch.ones(2), torch.full((2,), 0.75), torch.full((2,), 0.50))
  assert torch.all(state.score > 0.8)
  assert torch.allclose(state.entropy, torch.zeros(2))
  paid = refinement_return(state, "pronk", failed, failed, 0.1, 1 / 0.3)
  state.update_jumps(torch.ones(2), torch.full((2,), 0.75), torch.full((2,), 0.50))
  unpaid = refinement_return(state, "pronk", failed, failed, 0.1, 1 / 0.3)
  assert torch.allclose(paid - unpaid, 0.2 * state.mean)
  assert torch.all(state.jump_count == 1)
  state.reset(torch.tensor([0]))
  assert state.jump_count.tolist() == [0, 1]

  angles = torch.linspace(0, math.tau, 33)
  rotation = torch.zeros((len(angles), 4))
  rotation[:, 0] = (angles / 2).cos()
  rotation[:, 2] = -(angles / 2).sin()
  rotation[::2] *= -1
  assert torch.allclose(
    sagittal_increment(rotation[:-1], rotation[1:]).sum(), angles[-1]
  )


def check_masks(env):
  model = env.sim.mj_model
  floor = next(
    geom.id
    for geom in (model.geom(i) for i in range(model.ngeom))
    if geom.bodyid[0] == model.body("terrain").id
  )
  knee = model.geom("robot/FR_calf1_collision").id
  other_foot = model.geom("robot/FL_foot_collision").id
  visual = next(i for i in range(model.ngeom) if model.geom_group[i] == 2)

  def masks_allow(first, second):
    types, affinities = model.geom_contype, model.geom_conaffinity
    return bool(
      (types[first] & affinities[second]) or (types[second] & affinities[first])
    )

  assert masks_allow(knee, floor)
  assert masks_allow(knee, other_foot)
  assert not masks_allow(knee, visual)

  # Find native MuJoCo poses with actual self-contact, then
  # replay those poses through the batched sensors.
  native = mujoco.MjData(model)
  native.qpos[:] = model.key_qpos[0]
  robot = env.scene["robot"]
  root_z = int(robot.data.indexing.free_joint_q_adr[2])
  native.qpos[root_z] = 1.0
  joint_ids = robot.data.indexing.joint_ids
  addresses = model.jnt_qposadr[joint_ids.cpu().numpy()]
  ranges = torch.as_tensor(model.jnt_range[joint_ids.cpu().numpy()])
  generator = torch.Generator().manual_seed(8)
  for _ in range(100):
    native.qpos[addresses] = (
      ranges[:, 0] + torch.rand(12, generator=generator) * ranges.diff().squeeze(1)
    ).numpy()
    mujoco.mj_forward(model, native)
    if native.ncon:
      break
  else:
    raise AssertionError("No self-contact pose found")
  env.reset()
  pose = robot.data.root_link_pose_w.clone()
  pose[:, 2] = 1.0
  robot.write_root_link_pose_to_sim(pose)
  joints = torch.tensor(native.qpos[addresses], dtype=torch.float32).expand(2, -1)
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()
  assert (env.scene["self_contact"].data.found > 0).all()

  knee_geoms = {
    model.geom(f"robot/{leg}_calf1_collision").id for leg in ("FR", "FL", "RR", "RL")
  }
  native.qpos[root_z] = 0.15
  for _ in range(100):
    native.qpos[addresses] = (
      ranges[:, 0] + torch.rand(12, generator=generator) * ranges.diff().squeeze(1)
    ).numpy()
    mujoco.mj_forward(model, native)
    if any(
      floor in c.geom and any(g in knee_geoms for g in c.geom) for c in native.contact
    ):
      break
  else:
    raise AssertionError("No knee-ground contact pose found")
  pose[:, 2] = 0.15
  robot.write_root_link_pose_to_sim(pose)
  joints = torch.tensor(native.qpos[addresses], dtype=torch.float32).expand(2, -1)
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()
  assert (env.scene["knees"].data.found > 0).any(dim=-1).all()


def check_simulation(env):
  action = control(env)
  for motion in ("in_place", "forward", "pronk", "flip"):
    action.cfg.motion = motion
    observations, _ = env.reset()
    assert observations["actor"].shape == (2, 16)
    assert action.features().shape == (2, 15)
    total, average = foot_load(env)
    assert not total.any() and not average.any()
    for _ in range(12):
      obs, reward, failed, timeout, _ = env.step(action.home_action)
      assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
      assert not (failed | timeout).any()
    assert (foot_load(env)[0] > 0).all()
    assert not env.scene["self_contact"].data.found.any()

    robot = env.scene["robot"]
    robot.write_root_link_velocity_to_sim(
      torch.tensor([[0.0, 0, 2, 0, 0, 0]]).expand(2, -1)
    )
    for _ in range(4):
      obs, _, failed, timeout, _ = env.step(action.home_action)
      assert not (failed | timeout).any()
    assert obs["actor"][:, -1].all()
    assert (action.state.peak_height > action.state.origin[:, 2]).all()

    # A low base fails on the same step the other environment times out.
    pose = robot.data.root_link_pose_w[:1].clone()
    pose[:, 2] = 0.08
    robot.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0]))
    env.episode_length_buf[:] = env.max_episode_length - 1
    _, reward, failed, timeout, _ = env.step(action.home_action)
    assert failed.tolist() == [True, False]
    assert timeout.tolist() == [False, True]
    assert torch.isfinite(reward).all()
    print(f"{motion}: observation, contact, reward and termination checks passed")


def main():
  cfg = make_env_cfg(play=True)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    check_rewards(env)
    check_masks(env)
    check_simulation(env)
  finally:
    env.close()


if __name__ == "__main__":
  main()
