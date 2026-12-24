"""Go2 acrobatics task registration."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import make_env_cfg
from .rl import AcrobatRunner, make_runner_cfg

register_mjlab_task(
  task_id="Unitree-Go2-Acrobatics",
  env_cfg=make_env_cfg(),
  play_env_cfg=make_env_cfg(play=True),
  rl_cfg=make_runner_cfg(),
  runner_cls=AcrobatRunner,
)
