"""Flat-plane Go2 acrobatics environment."""

from dataclasses import replace

from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  ObservationGroupCfg,
  ObservationTermCfg,
  RewardTermCfg,
  TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from src.assets.robots import get_go2_robot_cfg

from .mdp.control import LEGS, AcrobatActionCfg, actor_observation
from .mdp.rewards import failure, reward, timeout


def make_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  robot = get_go2_robot_cfg()
  articulation = robot.articulation
  assert articulation is not None
  # Retain the Go2 motor limits and armature. Explicit PD lets ARS soften
  # touchdown per environment without changing the compiled model.
  robot.articulation = replace(
    articulation,
    actuators=tuple(
      BuiltinMotorActuatorCfg(
        target_names_expr=actuator.target_names_expr,
        effort_limit=actuator.effort_limit,
        armature=actuator.armature,
        frictionloss=actuator.frictionloss,
      )
      for actuator in articulation.actuators
    ),
  )
  robot.collisions = tuple(
    replace(collision, contype=2, conaffinity=3) for collision in robot.collisions
  )

  terrain = ContactMatch(mode="body", pattern="terrain")
  sensors = (
    ContactSensorCfg(
      name="feet",
      primary=ContactMatch(
        mode="geom",
        entity="robot",
        pattern=tuple(f"{leg}_foot_collision" for leg in LEGS),
      ),
      secondary=terrain,
      reduce="netforce",
    ),
    ContactSensorCfg(
      name="knees",
      primary=ContactMatch(
        mode="geom",
        entity="robot",
        pattern=tuple(f"{leg}_calf1_collision" for leg in LEGS),
      ),
      secondary=terrain,
      fields=("found",),
      reduce="none",
    ),
    ContactSensorCfg(
      name="self_contact",
      primary=ContactMatch(mode="subtree", entity="robot", pattern="base_link"),
      secondary=ContactMatch(mode="subtree", entity="robot", pattern="base_link"),
      fields=("found",),
      reduce="none",
    ),
  )
  observations = {
    group: ObservationGroupCfg(
      terms={
        "acrobat": ObservationTermCfg(func=actor_observation, params={"noisy": noisy})
      }
    )
    for group, noisy in (("actor", not play), ("critic", False))
  }
  return ManagerBasedRlEnvCfg(
    decimation=5,
    episode_length_s=5.0,
    is_finite_horizon=True,
    scale_rewards_by_dt=False,
    scene=SceneCfg(
      num_envs=1 if play else 1024,
      env_spacing=3.0,
      entities={"robot": robot},
      sensors=sensors,
      terrain=TerrainEntityCfg(terrain_type="plane"),
    ),
    sim=SimulationCfg(
      njmax=300, contact_sensor_maxmatch=64, mujoco=MujocoCfg(timestep=0.004)
    ),
    viewer=ViewerConfig(
      entity_name="robot", body_name="base_link", distance=2.0, elevation=-12
    ),
    observations=observations,
    actions={"acrobat": AcrobatActionCfg(entity_name="robot")},
    terminations={
      "failure": TerminationTermCfg(func=failure),
      "timeout": TerminationTermCfg(func=timeout, time_out=True),
    },
    rewards={
      "acrobat": RewardTermCfg(
        func=reward,
        weight=1.0,
        params={
          "imitation_scale": 1.0,
          "imitation_rate": 0.35,
          "torque_rate": 0.1,
          "entropy_rate": 1 / 0.3,
        },
      )
    },
  )
