# Unitree RL Lab G1 locomotion

This adapter runs the released G1 29-DOF velocity policy from
[Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3),
revision `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3`, deployment
`deploy/robots/g1_29dof/config/policy/velocity/v0`. The upstream license is preserved
in [LICENCE](LICENCE). Only the `unitree_lab` adapter / `g1_lab` deployment is supported.

## Installation and use

From the benchmark root, use the native simulator environment with `numpy`,
`PyYAML`, `omegaconf`, and `onnxruntime` installed:

```bash
python scripts/install_unitree_lab.py
python scripts/eval_navigation.py --task /absolute/path/to/task --reference-route \
  --follower pure_p --locomotion-policy g1_lab \
  --output /absolute/path/to/new-run
```

Use `--server ws://127.0.0.1:19001` instead of `--reference-route` for a navigation
model service. Installation verifies
SHA-256 for the original ONNX, deployment YAML, and license, preserves the files
under ignored `checkpoints/unitree_lab/`, and writes `SOURCE.json` provenance.
Existing files that differ from the pinned release are rejected. No robot SDK,
DDS connection, training environment, or source checkout is needed at runtime.

## Native contract and adaptations

- Commands are body-frame `[vx, vy, yaw_rate]` in m/s and rad/s. The released ranges
  are `vx=[-0.5,1.0]`, `vy=[-0.3,0.3]`, `yaw_rate=[-0.2,0.2]`. They come from the
  deployment YAML; out-of-range commands raise errors. The shared follower applies
  the policy command bounds. This export's small yaw range is retained.
- The required robot has all 29 G1 body joints. Joint names identify state and
  output order; `joint_ids_map` maps SDK joint order to the training policy order.
  Deployment gains are in SDK order, while action offset/scale and default pose
  are in policy order. No position or velocity is mapped merely by array length.
- The native control period is `deploy.yaml:step_dt=0.02` seconds (50 Hz), read
  independently by `describe()` and the runtime and checked for agreement. The
  upstream training configuration uses 0.005-second physics and decimation four.
  This benchmark also uses 200 Hz physics with four substeps per policy call.
  Upstream's separate MuJoCo simulation deployment uses its scene's 0.002-second
  default; that is a different simulator configuration from the training preset.
- The released model has one 480-value observation input and 29 joint-position
  action outputs. Observation terms follow deployment insertion order and use
  five-frame, oldest-to-newest history per term: angular velocity, projected
  gravity, command, joint-position offset, joint velocity, previous action.
  Native clipping precedes scaling. Quaternion input is normalized wxyz;
  angular velocity and projected gravity use the pelvis frame.
- Actions use the deployment scale and offset (released scale 0.25), then map back
  to SDK joint names. History stores the unscaled policy output, matching native
  `last_action`. A local initial-pose override does not change this trained offset.
- Reset clears observation history, phase and previous actions. The first measured
  observation seeds history; the benchmark does not reproduce the physical
  robot's stand-up/interpolation or joystick procedure. Initialization runs 100
  zero-command policy steps at the configured root height. The benchmark root
  height is 0.84 m above the task floor: the previous 0.76 m start repeatedly
  destabilized this deployment in the S179 scene during zero-command
  initialization. Changing only that height to 0.84 m passed repeated resets and
  a further three seconds of standing; the measured minimum height was about
  0.789 m. This is a benchmark-asset initialization adaptation, not a change to
  the released policy, native joint pose, or action offsets. A new path segment
  keeps policy history and physical state. Navigation STOP ends the episode
  without a further policy or physics step; zero velocity is a separate input.
- The benchmark G1 asset is retained, including its fixed finger pose, rigid-body
  inertias, collision geometry and joint position limits. `config.py` supplies
  native default joint positions and PD gains from the released deployment YAML,
  plus motor rotor armatures and effort/velocity limits from the pinned upstream
  `UNITREE_G1_29DOF_CFG` Isaac asset. All 29 armatures are 0.01 kg m². Hip pitch/yaw
  and waist yaw use 88 Nm / 32 rad/s; hip roll/knee use 139 Nm / 20 rad/s;
  wrist pitch/yaw use 5 Nm / 22 rad/s; the remaining joints use 25 Nm / 37 rad/s.
  Shared robot actuation applies these sparse values and explicit YAML overrides;
  unmentioned fields retain robot defaults. Deployment PD gains are retained even
  where the current training preset differs. This is an asset transfer, not an
  exact training-world replica.

`describe()` reads only the YAML and does not load weights or create a simulator.
`create()` opens a CPU ONNX Runtime session. The adapter owns inference/history;
the shared executor owns physics, timing, budgets, and termination.

## Validation

The adapter tests cover named joint permutation, SDK gain ordering, term-major
history, native clip-before-scale, action decoding, reset and invalid inputs.
With installed weights they also compare native ONNX inference against a
source-derived observation fixture. Set `UNITREE_LAB_SOURCE` to a checkout of the
pinned source to compile and execute the unmodified upstream C++ observation-term
history/clip/scale implementation; this optional check requires `g++`, not DDS.
An additional optional check evaluates the unmodified upstream G1 actuator
declaration and compares every motor armature and limit. The tests passed with
both upstream checks and the installed export (seven tests).

The completed 200 Hz validation used CPU PhysX with Fabric, 50 Hz policy updates,
and `g1_folded_thumbs.usda` (29 joints, 30 bodies). With the native motor overrides
applied, the 0.5 m straight segment completed in 154 control steps. The following
90-degree turn exhausted the 2,000-control-step episode budget: final yaw was
−0.003 rad against a target of approximately 1.562 rad, while the robot remained
upright. The original ±0.2 rad/s yaw-command bounds were retained. This run failed
the full smoke and did not reach the second episode or STOP checks; turning on
this asset remains unresolved.
The final run includes shared reset synchronization and passed its first exact
configured-start and first-physics-step checks. The turn failure persisted after
that correction; repeated physical reset remains outside this failed run's scope.

The default velocity follower is `pure_p` (position gain 2.0, yaw gain 1.5).
The earlier TOPPRA-based validation above remains historical evidence and does
not establish performance of this new follower.

## Pure P physical check (2026-11-02)

The production `pure_p` follower used position gain 2.0, yaw gain 1.2, existing
velocity/slew limits and unchanged endpoint/stationary checks. One S179 hallway
pose was tested with three consecutive 0.15 m segments, 1 m straight motion,
and a 45-degree turn, under a 30 s simulation budget per case.
With root height 0.84 m, translation completed in 3.06 s and 7.30 s. The turn exhausted 30 s with 44.4 degrees of yaw error while the robot remained upright; initialization repair does not resolve that turning limitation under the original command bounds.
These single-seed checks are not full VLN navigation validation.
