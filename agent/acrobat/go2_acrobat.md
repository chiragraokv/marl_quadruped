# Go2 acrobatics — coding brief

Port [Vezzi et al., §§II–IV and Appendices B–C](https://arxiv.org/pdf/2309.09682) from rigid Go1/PyBullet to rigid Go2/MuJoCo. **Defaults** below resolve omissions or discrepancies using the [authors’ tasks](https://github.com/francescovezzi/quadruped-springs/blob/41dae4da48a404dc82b48adb25d0dd650b5237a2/quadruped_spring/env/tasks/robot_tasks.py) and [imitation code](https://github.com/francescovezzi/quadruped-springs/blob/41dae4da48a404dc82b48adb25d0dd650b5237a2/quadruped_spring/env/tasks/task_base.py). Validate these starting values in simulation. The paper reports difficulty flipping without springs.

## Isolated task

- Add only `src/tasks/acrobatics/` with local env, MDP, ARS trainer and PPO runner/config. Auto-discovery via `src/tasks/__init__.py`. Register train/play with `register_mjlab_task` as `Unitree-Go2-Acrobatics`. Select one motion per run (`in_place` default, `forward`, `pronk`, `flip`). Save motion and stage with checkpoints.
- Build a fresh flat-plane config with `get_go2_robot_cfg()`. Follow `src/tasks/velocity/config/go2/` for registration and contact matching only. Keep existing tasks, shared assets and scripts untouched. Exclude velocity commands, terrain scans, locomotion rewards and curricula.

## Signals and control

| Source | Use |
|---|---|
| Base world pose and velocity | Height h above plane, vertical speed vz, pitch θ (rad), upright dot Rzz, forward displacement x along reset heading. For flips accumulate signed sagittal rotation φ from successive orientations, positive backward, continuous through 2π. |
| 12 joint positions and velocities | Average left/right by joint type separately for rear and front, yielding q[6], qdot[6]. Use rear calf/thigh/hip then front calf/thigh/hip. Mirror hip signs into a common frame and invert on output. |
| Four foot contacts | Match FR/FL/RR/RL `*_foot_collision` against terrain, read found and net force per foot. F = sum of force magnitudes (N), f = F / max(contact count,1). Flight iff F ≈ 0. |
| Collision flags | Knee-ground via proximal `*_calf1_collision` as Go2 proxy, plus robot self-contact between collidable links. Verify collision masks. |
| Applied joint torques | Pair as for q. Δτ = L2 change of six torques since previous control step. For pronking accumulate E += sum(abs(τᵢ qdotᵢ)) dt over all 12 motors (J, default). |

Actor input = [h,vz,θ,q,qdot] (15), PPO appends flight bit (16). Use configurable white noise on continuous inputs. Map six clipped actions linearly from [-1,1] to joint limits, expand symmetrically and apply position PD. End on timeout or failure (h < 0.1 m, knee contact, self-collision, or Rzz < 0.85 except flips). Failure takes precedence over timeout.

1. Train affine ARS (Ws+b) on terminal return. Low-pass actions. Use learned takeoff, home pose in flight, softer home PD on descending touchdown (vz < 0 and F > 0). Re-arm for repeated jumps.
2. Warm-start PPO with only `wa exp(-wb ||a-a_teacher||²)`, matching normalized actions from the frozen full ARS controller. **Default** wa=1, wb=0.35 (paper omits both, authors use unsquared norm). PPO controls all phases directly without filter.
3. Continue PPO from warm-start with motion rewards only. Paper uses tanh 64×64, learning rate 2e-4, batch 4096, γ=0.999, clip 0.14.

## Jump rewards — Eqs. 3–12, Tables III–IV

G(a,b,u) = a exp(-b abs(u)). H,D,T = episode maxima of h,d,abs(θ). Use d=abs(x) in place and x forward. C clips to [0,1]. OK means timeout without failure. Apply coefficients once, compensating for any mjlab reward dt scaling. Evaluate terminal terms once before reset.

**ARS** pays zero until done. Paper Hn=C(H/hf), Dn=C(D/df). In-place hf=0.9, forward hf=0.3 and df=1.3 (meters). In-place df unspecified, default 1 m.

| Motion | Terminal base | Add if OK | Add if failed |
|---|---|---|---|
| In place | Hn × [G(.3,.0225,T)+G(.05,.05,Dn)+.7] | .1 Hn | −.08−.064 Hn |
| Forward | Hn × [G(.25,.0225,T)+.5 Dn+ch] | .1(Hn+Dn) | −.08−.096(Hn+Dn) |

**ARS defaults** use ch=.25 (Table III prints 25) and Hn=C((H−h_reset)/hf) as in the authors’ code, since standing can saturate 0.3 m. Keep the paper equations above for other terms. The code also uses squared-error kernels with divisor b and halves the forward bonus argument.

**PPO refinement** sums each column per control step, plus the indicated terminal adjustment. Brackets denote indicator functions.

| Term | In place | Forward |
|---|---|---|
| Height | .01 h [.29 ≤ h ≤ 1.3] | .0065 h [.29 ≤ h ≤ 1.1] |
| Landing force | −.00015 f [f ≥ 800] | −.00012 f [f ≥ 800] |
| Distance | G(.00065,40,d) | .0152 d |
| Torque smoothness | G(.003,.1,Δτ) | same |
| Pitch | G(.0042,26,θ) | same |
| Terminal | −.25 H on failure, else 0 | .025(H+D) if OK, else 0 |

## Appendix B — additional motions

The paper gives formulas only. All numbers below are **proposed defaults** adapted from the authors’ implementation.

- **Pronk, Eqs. 13–15.** At each touchdown after flight, score p=.3 Hn+.7 Dn using per-jump rise and forward travel (scales .45 and .6 m). Track mean M, max P, count N above .7, elapsed fraction t and Shannon entropy S of scores normalized by their sum. Use zero for empty/zero totals.
- ARS terminal = .8 M [G(.15,.0225,T)+.4 t+.2 S+.25]+.2 P+.1 N+.2 M [OK].
- PPO uses forward terms plus G(.0035,.01,E) and, once per jump with p>.8, .2 M [G(.35,1/.3,S)+.65]. Keep entropy and torque kernels independently configurable.
- **Flip, Eqs. 16–17.** U=C(max φ/(2π)). ARS terminal = .4 H+.4 U+H U+.2 [OK]. PPO keeps height, contact and smoothness from in-place, drops distance, replaces pitch with .014 φ and terminal with .2 H U [OK]. Appendix B calls pitch proportional but prints Gθ(θ). Follow the authors’ linear implementation, gated at h>.5 m.

**Checks** — Run `python scripts/list_envs.py`, verify existing IDs and smoke-test all motions. Batch state on device, update once per step, clear only reset environments. Check standing versus takeoff, zero-contact division, threshold boundaries, single touchdown payouts, full flip rotation, and failure versus timeout returns.
