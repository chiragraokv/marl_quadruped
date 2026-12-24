# Reward Hacking in Multi-Agent Quadruped Locomotion

## Project objective

Conventional quadruped locomotion policies typically use a single agent that observes the robot and its environment and produces 12 joint-angle targets, corresponding to the robot’s 12 degrees of freedom. This project explores an alternative architecture: one agent per leg, using localized observations, a leg-identity signal, and a shared model. The goal is to investigate whether this design can produce coordinated, visually acceptable gaits while tracking a target velocity on flat terrain.

The reward-hacking framing follows Pan, Bhatia, and Steinhardt (2022), who define reward hacking as agents that “exploit gaps in misspecified reward functions.” Their study shows that, across their test environments, agents can achieve higher proxy reward while performing worse according to the intended reward. The present locomotion experiments offer a related example: reward increased while the observed gait diverged from the project’s intended behavior. This is an interpretation of the experiments, not a direct replication of the paper’s results; the locomotion study does not independently measure a formal “true reward” or test changes in agent capability.

## Model and observations

### Actor

The actor is a `MASQActorModel` based on `rsl_rl.RNNModel`. Each leg’s observation is processed by a one-layer GRU with an input size of 35 and a hidden size of 256. The GRU output is passed through a shared MLP:

```text
256 → 1024 → 512 → 256 → 128 → 3
```

The actor produces three outputs per leg.

Each leg receives the following 35-dimensional observation:

| Observation | Dimensions |
|---|---:|
| Joint position | 3 |
| Joint velocity | 3 |
| Previous action | 3 |
| Action from two steps earlier | 3 |
| Temporal gait director | 1 |
| Projected gravity | 3 |
| Velocity/gait command | 15 |
| Body linear velocity | 3 |
| Leg ID | 1 |
| **Total** | **35** |

The leg identity signal is described as 2-bit, while the observation list allocates one dimension to leg ID. The exact encoding should be specified for reproducibility.

### Critic

The critic receives a 73-dimensional observation containing information from all four legs:

| Observation | Dimensions |
|---|---:|
| All joint positions | 12 |
| All joint velocities | 12 |
| Previous actions | 12 |
| Actions from two steps earlier | 12 |
| Temporal directors for all legs | 4 |
| Projected gravity | 3 |
| Velocity/gait command | 15 |
| Body linear velocity | 3 |
| **Total** | **73** |

## Reward evolution and observed behavior

The initial reward configuration used the standard velocity-tracking reward functions from `unitree_rl_mjlab`. In this multi-agent setup, the quadruped did not learn a gait that met the project’s visual and locomotion objectives. The following versions describe the reward changes and the behavior observed during training.

### V1: Exponential velocity-tracking reward

The first revision used an exponential kernel for linear and angular velocity tracking:

```text
exp(-||v_cmd - v_b||^2 / sigma_t)
```

Here, `v_cmd` is the target velocity, `v_b` is the current velocity, and `sigma_t` is a small scale parameter. The reward is maximized when the commanded and measured velocities match.

The reward was intended to represent velocity tracking, but this formulation did not produce the desired sustained gait. The quadruped fell and the episode terminated. A survival reward was therefore added. This illustrates a general risk discussed by Pan et al. (2022): optimizing a measurable proxy does not guarantee the intended behavior, even when both are designed to represent the same goal.

For reproducibility, the scale parameter and whether linear and angular errors use separate scales should be stated. These error types have different units and magnitudes unless they are normalized.

### V2: Survival reward

The next revision focused on survival, using a time-dependent reward:

```text
1 - exp(-t / tau_s)
```

where `tau_s = 1.0 s` and `t` is elapsed time. The reward was multiplied by a ramp increasing from 0 to 1 over the first 200 PPO iterations. This served as a warm-up during training, allowing the model to make mistakes while the survival term’s influence increased gradually.

The reward increases with survival time and approaches 1. The intended purpose was to encourage the policy to remain upright while it learned. However, because velocity-tracking error was not sufficiently penalized, the model learned to stand still: tracking contributed little or no reward at high error, while remaining upright continued to earn a positive survival reward. The policy therefore favored survival over commanded movement.

The survival term directly rewards longer episode duration; it does not, by itself, reward exploration. The exploration interpretation depends on how it interacts with the task, policy, and other reward terms.

### V3: Stance-time and stand-still penalties

To address the stationary behavior, two penalties were introduced.

The first penalized excessive foot stance time:

```text
sum(max(0, t_stance_i - stance_limit) for foot_i in contact)
```

The stance limit was approximately 1.0–1.5 seconds. This term was intended to penalize a foot remaining planted for too long.

The second term penalized low joint motion when the commanded planar velocity was nonzero:

```text
||v_cmd_xy|| > eps_cmd ? exp(-||qdot||^2 / sigma_still) : 0
```

Here, `eps_cmd = 0.1 m/s` and `sigma_still = 0.1`. The intended effect was to penalize near-zero joint velocity under an active command while imposing no stand-still cost for a near-zero command.

Both expressions are nonnegative as written. Their effect as penalties therefore depends on their sign and weight in the total reward—for example, whether they are subtracted with positive coefficients. The intended proxy objective was to discourage planted feet and standing still under active commands while continuing to reward survival and command following.

### V4: Velocity tracking and movement incentives

The linear-velocity reward combined an exponential tracking term with a linear penalty beyond a threshold:

```text
exp(-e^2 / sigma_lin) - 2.0 * max(0, e - thr_lin)
```

where `e = ||v_cmd_xy - v_b_xy||` is the planar velocity error in m/s, `thr_lin = 0.2 m/s`, and `sigma_lin = 0.25`.

The exponential term rewards small tracking errors. The linear penalty begins when the error exceeds `thr_lin` and grows with additional error. The threshold marks where the penalty begins; it does not, by itself, mark where the total reward becomes negative. With the stated parameter values, the exponential term is still about 0.85 at an error of 0.2 m/s. The error at which the combined reward becomes negative depends on both terms.

An additional “alive and moving” term was used:

```text
1[||v_cmd_xy|| > eps_cmd] * (2 * tanh(||v_b_xy|| / v_min) - 1)
```

Here, `v_cmd_xy` is the commanded planar velocity and `eps_cmd = 0.1 m/s`. Under an active command, this term equals -1 at zero body speed and increases toward 1 as speed rises. Because it depends on body-speed magnitude rather than alignment with the commanded direction, it encourages movement but does not, by itself, ensure accurate velocity tracking.

With this combination of rewards, the quadruped began leaping forward with all four legs. The unusual gait appeared to satisfy the movement and tracking incentives well enough to achieve a high reward, but it did not match the intended gait. Training graphs and aggregate metrics suggested successful learning, while visual inspection revealed a mismatch between the metrics and the desired behavior. This is consistent with the central concern in reward-misspecification research: proxy reward alone may not reveal whether the policy is achieving the intended outcome.

The observed gait also raised the question of whether the agents had learned useful coordination for patterns such as a trot, gallop, or pace. The behavior alone does not establish that the leg-identity observation failed or that the agents did not collaborate. Those explanations require targeted ablations and gait measurements. For example, removing the leg-identity input or changing the shared-policy setup could help test the roles of the observation and architecture.

## Lessons and next steps

These experiments show why reward terms need to be evaluated against the intended behavior, rather than judged only by their numerical values. Survival incentives can dominate velocity tracking; movement incentives can reward speed without direction; and a high aggregate reward can conceal an undesirable gait. Visual inspection was essential for detecting this mismatch.

Pan et al. (2022) emphasize that reward hacking can arise when an agent exploits gaps between a proxy and the intended objective, and that proxy reward may not reliably indicate true performance. The quadruped results motivate a similar caution, while remaining specific to this task and its evaluation. A stronger claim about reward hacking would require an explicit evaluation of the intended outcome, separate from the optimized reward—for example, command-tracking error, falls, foot-contact timing, gait symmetry, and human assessment of gait quality.

The project remains a work in progress. Further ablation studies are needed to isolate the effects of reward terms, the leg-identity signal, and the model architecture. Reward-hacking observations alone do not establish that this MARL setup can learn a desirable gait. Future work should report reward weights, units, termination conditions, command distributions, training and evaluation procedures, and the definitions of all reported metrics. Improvements to the model and observation design may also be needed for reliable coordination across leg agents.

## Reference

Pan, A., Bhatia, K., & Steinhardt, J. (2022). *The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models*. International Conference on Learning Representations (ICLR 2022). [arXiv:2201.03544](https://arxiv.org/abs/2201.03544).
