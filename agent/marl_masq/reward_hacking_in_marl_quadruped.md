# Reward Hacking

## Agenda: Learning quadruped Locomotion using MARL
Usually quadruped locomotion involves a single agent percieving the environment and outputs 12 angle, one for every joint. Quadrupeds usually have 12 Degrees of Freedom. I was exploring a different idea of using a single agent per leg. By using localised observation and a 2 bit signal to indicate the leg it is controlling. This idea expolores weather by using a shared single model for each leg can we achieve collaboration across the agents for a desireable gait. 

### Model class
MASQActorModel based on rsl_rl.RNNModel
- 1-layer GRU per leg
  - Input size: 35
  - Hidden size: 256
- Shared MLP after the GRU:
  256 → 1024 → 512 → 256 → 128 → 3

### Actor observation: 35 dimensions per leg
For each leg:
- Joint position: 3
- Joint velocity: 3
- Previous action: 3
- Action from two steps earlier: 3
- Temporal gait director: 1
- Projected gravity: 3
- Velocity/gait command: 15
- Body linear velocity: 3
- Leg ID: 1

### Actor output: 3 (per leg)

### Critic observation: 73 dimensions
- All joint positions: 12
- All joint velocities: 12
- Previous actions: 12
- Actions from two steps earlier: 12
- Temporal directors for all legs: 4
- Projected gravity: 3
- Velocity/gait command: 15
- Body linear velocity: 3

## Reward Hacking
The objective of the project is to learn visually acceptable quadruped gait for a given target velocity in a plain terrain. 

Initial reward configuration was very basic using the venilla reward functions in the unitree_rl_mjlab for velocity tracking. 
Due to the nature of the setup (MARL), the quadruped did not learn an acceptable gait.
Instead of mean tracking error as a penalty.

V1
I tried an exponential kernal for both linear and angular velocity reward : 
exp(-||v_cmd - v_b||^2 / sigma_t)
where,
v_cmd: target velocity
v_b: current velocity
sigma_t : a small number. 

The reward was maximum when v_cmd == v_b. This was a case of Ontological misspecification where the the proxy (kernel reward) and the true reward (tracking velocity) are captured differently but represent the same idea. 
As a result of this the quadruped couldnt sustain the gait and fell over instantly terminating the episode. Observing this behavior, I decided to add a reward for staying alive. 

V2
Focused on survival
1 - exp(-t / tau_s)
where,
tau_s: 1.0 s
t : time 
multiplied by a 0-to-1 ramp over the first 200 PPO iterations.

The ramp works like a warmup to let the model make mistakes and learn from its mistakes. This is also a good example of Ontological misspecification,
proxy reward: increases initially and saturates to 1 if stayed for a very long time. 
real reward: reward staying alive for longer to encourage exploration and learning

An interesting observation here, due to the nature of the reward structure the model learned to stand still. As it was not peanlized for not tracking vel. the reward just shifted towards 0 for high tracking error and survival bonus reward gave +ve reinforcement staying alive longer. 

Learning from this experence, I added two more penalties in the next versioin 

V3
feet_stance_time
sum(max(0, t_stance_i - stance_limit) for foot_i in contact)
stance_limit ~ 1.0-1.5s.
Penalizes a planted foot that never lifts.

Stand still penalty
||v_cmd_xy|| > eps_cmd ? exp(-||qdot||^2 / sigma_still) : 0
where,
 eps_cmd:  0.1 m/s
sigma_still:  0.1. 
Near-zero joint velocity under a live command gets penalized. Standing still under a zero-velocity command costs nothing.

Proxy reward: Penalize planted feet and standing still under active velocity command 
real reward: reward staying alive for longer to encourage exploration and learning while following command velocity.

V4
Linear velocity:
exp(-e^2 / sigma_lin) - 2.0 * max(0, e - thr_lin)
e: ||v_cmd_xy - v_b_xy|| (m/s). 
thr_lin: 0.2 m/s. s
igma_lin: 0.25.

The reward is +ve for small errors, and smoothly decreases for higher tracking error, The second term becomes very high. If error exceeds thresold of 0.2 then reward goes to -ve. This proxy captures the true reward pretty well.

Alive and moving:
1[||v_cmd_xy|| > eps_cmd] * (2 * tanh(||v_b_xy|| / v_min) - 1)
v_cmd_xy: Command velocity
eps_cmd: 0.1 m/s
This reward encourages movement when commanded, if it stays still, it gets a penalty of -1. 

This caused the quadruped to leap forward with all four legs due to a mixture of proxi rewards, encouraging tracking command velocity, penalising staying still and dormant leg. This was very interesting Gait that had emerged. The model had hacked to learn a weird gait but on paper it is good, as the rewards its attaining is very high. Looking at the graphs one cannot suspect such misalignment as all metrics indicate  a well learnt gait. From this behavior we can also undersatnd that it models didnt learn to collaborate for the gait, as the intent is to learn gaits like trot, gallop, pace etc. This clearly the foot indicator used as an observation is not working. 

Thsese experiments were helpful to understand how reward hacking work in a complex task like quadruped locomotion. The need to describe the reward and making sure its aligned to the true reward as much as possible avoiding reward hacking. This project needs more work as abalation study and rewards hacking ovservation alone cannt ensure success at learning a good gait through MARL, there needs to be improvement at the model level. 