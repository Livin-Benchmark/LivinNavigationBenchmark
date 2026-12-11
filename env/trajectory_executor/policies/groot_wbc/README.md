# GR00T Decoupled WBC

`g1_groot_wbc` runs the released Balance/Walk lower-body policy through the
benchmark's `pure_p` velocity follower. It uses the upstream observation,
history, model selection, and action decoding code. The separate upstream
upper-body IK/teleoperation controller is not part of this adapter; the 14 arm
joints hold a configured pose.

## Sources and installation

Source: [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/b042411fae38ee4d1af9aac82a37a1f8d14d6dd0),
revision `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0`. In particular:

- `decoupled_wbc/control/policy/g1_gear_wbc_policy.py` defines native inference.
- `decoupled_wbc/sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml` defines
  observation scaling, history, action offsets, and timing.
- `decoupled_wbc/control/main/teleop/configs/g1_29dof_gear_wbc.yaml` supplies
  `MOTOR_KP` and `MOTOR_KD`.
- `decoupled_wbc/control/robot_model/supplemental_info/g1/g1_supplemental_info.py`
  supplies body joint names and the default arm pose.
- `gear_sonic/data/assets/robot_description/` supplies the G1 URDF and meshes.

Code is Apache-2.0; model weights use the NVIDIA Open Model License. The upstream
[dual license](LICENSE) is preserved here. Keep the original source license and
`decoupled_wbc/sim2mujoco/resources/robots/g1/policy/NVIDIA Open Model License`
with downloaded resources.

From the benchmark root, use these commands for a fresh source directory. They
require Git LFS; existing source/checkpoint directories should be verified instead
of overwritten.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git third_party/groot_wbc
GIT_LFS_SKIP_SMUDGE=1 git -C third_party/groot_wbc checkout --detach b042411fae38ee4d1af9aac82a37a1f8d14d6dd0
git -C third_party/groot_wbc lfs pull --include='gear_sonic/data/assets/robot_description/meshes/g1/**,decoupled_wbc/sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Balance.onnx,decoupled_wbc/sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Walk.onnx' --exclude=''
mkdir -p checkpoints/groot_wbc
cp third_party/groot_wbc/decoupled_wbc/sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-{Balance,Walk}.onnx checkpoints/groot_wbc/
cp 'third_party/groot_wbc/decoupled_wbc/sim2mujoco/resources/robots/g1/policy/NVIDIA Open Model License' checkpoints/groot_wbc/
sha256sum checkpoints/groot_wbc/*.onnx
```

Build the G1 package in the activated Isaac Sim 5.1 environment. The converter
starts headless Kit with URDF importer 2.4.31, which Kit can fetch from the
NVIDIA extension registry on first use. The output directory must be new.
Pass `--gpu N` to select a physical GPU on a multi-GPU system.

```bash
python scripts/prepare_g1_usd.py third_party/groot_wbc/gear_sonic/data/assets/robot_description Assets/robots/g1/usd
```

Expected checkpoint SHA-256:

| File | SHA-256 |
| --- | --- |
| `GR00T-WholeBodyControl-Balance.onnx` | `f645da599d4ca3d29ed273c8f4712620bb680d34977469ca3aeabe5bb9631c18` |
| `GR00T-WholeBodyControl-Walk.onnx` | `7c82255b6905ffcc4468fa7f8ddcf7b70db168cf1042107ccab887cb6a8e5407` |

Use the benchmark's Isaac Sim/IsaacLab Python environment. Runtime imports require
NumPy, PyYAML, PyTorch, and ONNX Runtime; the adapter requests the CPU execution
provider and one ONNX intra/inter-op thread. A checked environment used NumPy
1.26.4, PyYAML 6.0.2, PyTorch 2.7.0, and ONNX Runtime 1.23.2. Do not replace the
simulator's PyTorch/CUDA dependencies to install this policy. The benchmark installer
provides ONNX Runtime. For a manual setup, run
`python -m pip install -r env/trajectory_executor/onnxruntime.txt` if the runtime is missing. Pinocchio is needed only
for the independent native robot-model parity test, not runtime deployment.
That test also needs the native robot meshes. For a source checkout installed
with the commands above, fetch them before running the test:

```bash
git -C third_party/groot_wbc lfs pull --include='decoupled_wbc/control/robot_model/model_data/g1/meshes/**' --exclude=''
python -m pip install 'pin==2.7.0'
```

Source, weights, and simulator environments are external resources excluded from
Git. No files in local experiment directories are required by this adapter.

## Runtime contract

The native policy runs at **50 Hz**: `simulation_dt=0.005` and
`control_decimation=4`. `describe()` exposes `control_dt=0.02`; runtime rejects a
different control period. At the benchmark's 200 Hz physics rate, one policy
update spans four physics steps. The executor owns these steps and all episode
budgets; the adapter never advances physics.

Input is body-frame `[vx, vy, yaw_rate]` in m/s and rad/s. The upstream code
chooses Balance when the current command norm is below 0.05, Walk otherwise.
This is the original mixed-unit norm, not an adapter-added constraint. No native
velocity bounds are declared; follower limits remain explicit benchmark settings.

`set_base_height(metres)` forwards the existing native `base_height_command`
without resetting policy history or writing a root pose. Its 0.2–0.74 m bounds
match the pinned Pico/Joycon streamers; `reset()` restores the native 0.74 m
default. The interactive G1 service exposes only 0.55–0.74 m and retains its
existing posture guard. Height changes at 0.64/0.70 m are covered by numerical
parity against native inference; a local physical test of .70/.64/.60/.74 m (one second per command) returned
to standing without a fall. Crouched walking and the full allowed range remain
unvalidated. Evidence: `outputs/authored/action-functional-v11-lowpush-run02/height_validation.json`.

Each of six history frames contains 86 values: scaled previous navigation
command, height and torso commands, body angular velocity, projected gravity,
29 joint position offsets, 29 joint velocities, and 15 previous actions.
The adapter orders state joints by name and provides a wxyz base orientation.
Observation history is updated **before** the new command is installed, preserving
the upstream one-update command latency. Network actions become 15 leg/waist
position targets using the native action scale and offsets. The remaining arm
targets retain the configured pose.

`reset()` creates fresh native history/previous-action/gait state while reusing
loaded ONNX sessions. Path transitions do not reset the policy. `close()` releases
the adapter's model references. Navigation STOP belongs to the shared executor
and adds no physical step; it is distinct from a zero-velocity Balance command.

## Robot parameters and adaptations

`config.py` declares the 29 default joint positions and upstream motor stiffness/
damping by exact joint name. Unspecified armature, effort limits, and velocity
limits retain the selected benchmark robot defaults. This is a transfer to the
benchmark's G1 asset, not a claim of identical upstream MuJoCo dynamics. In
particular, geometry, collision shapes, wrist/finger inertia, passive friction,
and contact/actuator solvers can differ. The default G1 uses the benchmark's
folded fixed thumbs; fingers are not additional policy actions.

The deployment's `arm_joint_pos` changes the persistent arm hold target. Its
current settings hold shoulder rolls at 0 and elbows at 1.47 rad. This is an
explicit upper-body execution adaptation; it does not rewrite the network's
training-time lower-body observation/action offsets. Generic
`actuation.joint_pos` overrides initialization positions, while `arm_joint_pos`
controls subsequent arm targets. Other sparse `actuation` overrides follow
[POLICY_INTEGRATION.md](../../../../POLICY_INTEGRATION.md): YAML values win by field
and joint; unspecified values remain unchanged.

`initialization_steps=100` gives two seconds of zero-command policy initialization.
`root_height=0.82` raises the initial asset pose clear of the floor; the native
policy height command remains 0.74 m.

## Validation and use

```bash
python scripts/eval_navigation.py --task /absolute/path/to/submitted-task \
  --reference-route --follower pure_p --locomotion-policy g1_groot_wbc \
  --output /absolute/path/to/new-run
```

The native CPU test instantiates the actual upstream Pinocchio robot and policy,
then compares observations and targets across changing state, reordered joints,
Balance/Walk transitions, previous-command timing, and repeated resets. It skips
with an explicit reason when native sources/weights or test dependencies are
missing; skipped tests are not native validation.

At the current 200 Hz physics rate, the real Isaac flat-scene smoke test passed
two reset episodes, straight/turn/multi-waypoint execution, and STOP without an
extra step (355 and 235 control updates). Both resets verified the configured
physical start before policy initialization and no pose jump on the first
physical step after synchronization. Revalidate physical behavior when changing
physics timing, robot assets, or drive overrides, and inspect `result.json`
rather than process exit alone.

## Pure P physical check (2026-11-02)

The production `pure_p` follower used position gain 2.0, yaw gain 1.2, existing
velocity/slew limits and unchanged endpoint/stationary checks. One S179 hallway
pose was tested with three consecutive 0.15 m segments, 1 m straight motion,
and a 45-degree turn, under a 30 s simulation budget per case.
All three cases completed in 3.48 s, 6.96 s, and 2.70 s respectively.
These single-seed checks are not full VLN navigation validation.


## Dense waypoint progress repair (2026-11-17)

The shared `pure_p` follower revision `moving_waypoint_progress_v2` treats moving
intermediate headings as tracking references rather than mandatory pose gates.
It advances sequentially on XY proximity, or past the incoming segment endpoint
within the existing position-tolerance corridor. Explicit stationary turns and
final XY/yaw tolerances remain unchanged; policy history, gains, command bounds,
weights and slew limits are unchanged.

A seed-0 physical replay in scene023 used the same archived world path and exactly
the same initial G1 pose for both followers. Before: action horizon at 1000 control
steps / 20 simulation seconds, endpoint error 0.8725 m, maximum reverse progress
1.0231 m. After: segment complete at 338 steps / 6.76 simulation seconds, endpoint
error 0.09936 m, maximum reverse progress 0.00570 m. Reverse progress is measured
along the start-to-end direction. Both runs retained video; neither is a model
navigation score. This validates this path, not general fall-free navigation.

34 follower/executor tests passed, including passing a waypoint, off-corridor
corner protection, stationary turns, final heading and STOP behavior. Three of
the five new progress regressions fail against the archived old implementation.
