# Holosoma G1 locomotion

This adapter runs the official [Holosoma](https://github.com/amazon-far/holosoma)
FastSAC and PPO 29-DOF G1 locomotion exports at revision
`b739a6cb7b1f8b9918669f8f776edb1855bfda1a`. Upstream code and weights are
Apache-2.0; see the adjacent LICENSE and NOTICE. The adapter ports the native
locomotion inference loop to the benchmark's existing TaskEnv execution interface.

From the benchmark root, in the simulator environment with `numpy`, `onnx`,
`onnxruntime`, and the benchmark dependencies installed:

```bash
python scripts/install_holosoma.py
python scripts/eval_navigation.py --task /absolute/path/to/task \
  --server ws://127.0.0.1:19001 --follower pure_p \
  --locomotion-policy g1_holosoma_fastsac --output /absolute/path/to/new-run
```

Use `g1_holosoma_ppo` to select PPO. The weights stay under ignored
`checkpoints/holosoma/`. The installer verifies SHA-256 and preserves upstream
LICENSE/NOTICE. It also extracts each ONNX metadata mapping into a small
`*.deployment.json` sidecar with the source revision, source path, checkpoint
SHA-256, and native control period. `describe()` reads this sidecar without opening
the ONNX weights. The runtime opens the CPU inference session and verifies both
checkpoint SHA-256 and ONNX metadata against the sidecar before any command.
Rerun the installer to create sidecars for previously installed checkpoints.
No training framework or robot DDS transport is needed.

## Deployment semantics

- Input is body-frame `[vx, vy, yaw_rate]` in m/s and rad/s. Gains, command ranges
  and joint order come from ONNX metadata. Both pinned models use SDK joint order
  and ranges of ±1 for all three velocity components.
- The native preset supplies the default pose, 50 Hz period, one-frame observation,
  one-second gait cycle and action scale 0.25. Only the released
  `actor_obs [1,100] -> action [1,29]` locomotion exports are supported.
- Observation terms are sorted alphabetically, with angular velocity scaled by
  0.25 and joint velocity by 0.05. Root orientation is wxyz; projected gravity
  and angular velocity use the pelvis frame. The previous action is clipped to
  ±100 before storage and before scaling. All 29 joints are controlled.
- Gait updates before inference. Commands with planar norm below 0.01 and absolute
  yaw rate below 0.01 set both phases to π. Resuming motion starts at `[0, π]`.
  Programmatic commands are treated as walking-enabled input; there is no keyboard
  mode toggle or DDS process. Zero commands retain native standing-phase behavior.
- Episode reset clears action and phase state. The benchmark initializes directly
  into the native default pose at root height 0.76 m and runs 100 zero-command
  control steps; it does not reproduce the real-robot gantry/interpolation procedure.
- The existing benchmark G1 asset, inertia, armature, effort limits and implicit PD
  simulation are retained, with the checkpoint's joint gains applied. Physics is
  200 Hz (four substeps per policy step), matching the pinned upstream G1 training
  preset. The two training presets both select IsaacSim at 200 Hz; native
  `run_sim` defaults are IsaacSim 200 Hz, MuJoCo 2000 Hz and MJWarp 400 Hz, while
  the separate policy process remains at 50 Hz. This is a transfer to the benchmark asset,
  not a reproduction of Holosoma's training simulator or real-robot performance.
- Navigation STOP ends the episode without advancing physics, as for other
  benchmark policies. A zero-velocity command is a separate standing-control input.

The native reference is `holosoma_cpp/src/{policy,locomotion_policy,observation}.cpp`
and its `tests/python_reference/` implementation. Numerical parity verifies the
adapter math; actual velocity tracking must be measured in simulation.


## Configuration and lifecycle

`config.py` declares sparse default positions and gains. Shared
`env/robot_manager/actuation.py` applies them; the native period is a separate
`PolicyDescription.control_dt` field. Explicit deployment `actuation` entries
may override individual fields and joints. The adapter does not silently change
robot assets or physical limits. `g1_holosoma_fastsac.yml` and
`g1_holosoma_ppo.yml` select their own model and sidecar. Missing files, mismatched
metadata, invalid command ranges, wrong joint order, and period mismatches fail
explicitly. Runtime methods `reset`, `command`, and `close` own only policy state
and the ONNX session; physics and episode termination remain executor-owned.

## Validation

The adapter tests cover observation layout, shuffled state joints, standing and
walking transitions, action clipping and previous-action storage, reset, invalid
inputs, metadata-only description, and stale checkpoint/sidecar rejection. When
both exports are installed, the CPU inference test compares each actual ONNX
model against a source-derived standing observation/action fixture. Set
`HOLOSOMA_SOURCE` to the pinned upstream checkout to additionally compare phase
transitions against its unmodified Python reference method, without constructing
its hardware SDK. All nine tests passed with both installed models and that
upstream comparison enabled.

Completed 200 Hz validation used CPU PhysX with Fabric, 50 Hz policy
updates, and `g1_folded_thumbs.usda` (29 joints, 30 bodies). Both exports completed
the 0.5 m straight segment, 90-degree turn, and subsequent two-waypoint segment,
and STOP left the physical state and step counters unchanged. FastSAC used
374 / 246 control steps across the two episodes; PPO used 398 / 249. Final runs
include the shared reset synchronization fix. Both exports passed exact configured
root-pose/velocity checks before initialization and checks that the first physical
step does not restore the previous episode's pose. Reset synchronization itself
did not advance physics. These assertions establish physical reset behavior for
the tested single-robot, two-episode cases.

## Pure P physical check (2026-11-02)

The production `pure_p` follower used position gain 2.0, yaw gain 1.2, existing
velocity/slew limits and unchanged endpoint/stationary checks. One S179 hallway
pose was tested with three consecutive 0.15 m segments, 1 m straight motion,
and a 45-degree turn, under a 30 s simulation budget per case.
PPO completed the cases in 4.28 s, 6.20 s, and 2.32 s; FastSAC in 3.46 s, 5.82 s, and 2.30 s.
These single-seed checks are not full VLN navigation validation.
