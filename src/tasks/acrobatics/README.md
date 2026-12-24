# Unitree-Go2-Acrobatics

Train one motion per run on a flat plane in mjlab. The available motions are
`in_place` (default), `forward`, `pronk`, and `flip`. The rewards and training
stages follow the Go2 coding brief and the [Vezzi et al. paper](https://arxiv.org/abs/2309.09682).

Run these commands from the repository root with the environment from
`doc/setup_en.md` activated. `PYTHONPATH=.` selects this checkout when another
worktree has an editable install.

```bash
export PYTHONPATH=.
motion=in_place
teacher="logs/go2_acrobatics/${motion}_teacher.pt"

python -m src.tasks.acrobatics.ars train --motion "$motion" --output "$teacher"

python scripts/train.py Unitree-Go2-Acrobatics \
  --env.actions.acrobat.motion "$motion" \
  --env.actions.acrobat.stage imitation \
  --env.actions.acrobat.teacher-checkpoint "$teacher" \
  --agent.run-name "${motion}_imitation"

python scripts/train.py Unitree-Go2-Acrobatics \
  --env.actions.acrobat.motion "$motion" \
  --env.actions.acrobat.stage refinement \
  --agent.run-name "${motion}_refinement" \
  --agent.resume True --agent.load-run ".*_${motion}_imitation$"
```

ARS saves the affine teacher with the highest evaluated return to `--output`.
Imitation checkpoints include the frozen teacher. When refinement loads an
imitation checkpoint, it starts a new optimizer with the saved actor and critic
weights. To resume a stage, use that stage and select its run with
`--agent.load-run`. The default PPO mini-batch contains 4,096 samples
(1,024 environments × 16 steps ÷ 4 mini-batches on one device).

```bash
python -m src.tasks.acrobatics.ars play --checkpoint "$teacher"
python scripts/play.py Unitree-Go2-Acrobatics --checkpoint-file path/to/model_0.pt
```

Playback reads the saved motion. PPO uses direct position targets. The ARS
teacher additionally filters takeoff targets and reduces PD gains while
settling after touchdown. PPO imitation compares normalized position targets.

```bash
python scripts/list_envs.py
python -m src.tasks.acrobatics.smoke
```

The CPU smoke check exercises all four motions, zero-force flight, compiled
collision masks and self-contact sensing, touchdown scoring, full signed
rotation, and failure precedence over timeout. It uses forward simulation and
controlled state inputs. Learned motion quality requires training and evaluation.
For a small CPU PPO run, pass `--gpu-ids None` and lower
`--env.scene.num-envs` while keeping the rollout divisible by the mini-batch
count. Short ARS runs can use `--device cpu --iterations 1 --directions 2
--top-directions 1`.
