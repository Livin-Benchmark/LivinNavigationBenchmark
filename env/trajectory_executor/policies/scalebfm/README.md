# ScaleBFM Root-mode control

This adapter runs the released ScaleBFM G1 checkpoint in mode 0 (pelvis/root
control). The `toppra_root` follower samples the shared TOPPRA reference directly
as world pelvis poses. The learned policy outputs all 29 joint position targets,
including the arms. There is no P velocity controller or per-step root-state
correction in this path.

## Source and installation

- Source: [zengweishuai/ScaleBFM](https://github.com/zengweishuai/ScaleBFM), revision
  `abd6f17c02fe0baabc14709feb8d9ea4959aa621`.
- Native inference: `ScaleTrack/scripts/pretrain/rsl_rl/play_export_check_humanoid_transformer_onboard.py`.
- Checkpoint: [WeishuaiZeng/ScaleBFM](https://huggingface.co/WeishuaiZeng/ScaleBFM),
  `checkpoint/humanoid_transformer_m/model_22200.pt`, `metadata.json`, and
  `mode_table.pt`. Exact resource hashes are in [manifest.py](manifest.py).
- Runtime dependencies: the existing benchmark environment with PyTorch, NumPy,
  PyYAML, SciPy and TOPPRA. TensorRT, MuJoCo and the upstream training environment
  are not needed for inference.

Check out the source revision above at `third_party/scalebfm/`. Download the three
files listed above from the checkpoint's `checkpoint/humanoid_transformer_m/`
directory into `checkpoints/scalebfm/`. The adapter checks required resources
against [manifest.py](manifest.py) when loading the deployment. See [NOTICE](NOTICE)
for attribution and license scope.

The default deployment is
[`g1_scalebfm_root.yml`](../../../../env_cfg/trajectory_executor/locomotion_policy/g1_scalebfm_root.yml).
CPU inference is the default. `device: cuda:0` selects the first **visible** CUDA
device when the caller explicitly assigns a GPU. The adapter does not select a
physical GPU or alter visibility.

## Reference and timing contract

- Policy updates at the native **50 Hz** (`control_dt = 0.02 s`). Upstream simulator
  configuration uses **200 Hz physics**, four substeps per policy update.
- `describe()` reads metadata and actuator configuration without importing Torch,
  creating a simulator, or loading weights. `root_reference` declares the sampling
  offsets and pelvis height independently of the follower implementation.
- The released metadata requests frames `[0, 1, 2, 3, 4, 5]`: offsets
  `[0, 0.02, 0.04, 0.06, 0.08, 0.10]` seconds from the current command time. The
  shared follower takes these values from the policy description.
- [`RootPoseWindow`](../../commands.py) contains world XYZ in meters and unit
  quaternions in **wxyz** order. `toppra_root` generates level roll/pitch, planned
  yaw, and height `task floor_z + root_height` (native default 0.76 m).
- Initialization holds the measured initial XY/yaw and the requested pelvis
  height for 100 policy steps (2 seconds). It does not infer floor height from
  the moving robot. Samples beyond the reference duration clamp to the endpoint.
- A new path replaces the reference while keeping policy history and physical
  state. TOPPRA starts each new reference at zero reference speed, as specified
  by the shared reference generator. The measured robot velocity is preserved.
- Shared executor tolerances decide when a segment completes; its budgets and
  posture guards remain active. Navigation STOP performs no additional policy or
  physics update. `reset()` clears history and previous actions once per episode.

## Observations, actions and robot parameters

The original upstream class/function definitions are loaded from the verified
export source; CLI parsing and TensorRT export are not executed. `trace: true`
uses PyTorch tracing with trace checking at startup. The fixed single-robot tensor
shapes match the checkpoint. `trace: false` uses the original eager wrapper.

Proprioception uses three history frames of root orientation, body angular
velocity, named joint positions/velocities and previous unscaled actions. The
upstream wrapper preserves projected gravity, position offsets, velocity scale
0.05, task masks/time offsets, transformer history ordering, and output decoding
`native default position + action scale * action`. World target poses are rotated
into the measured root frame before inference. Joint ordering is mapped by name.

`config.py` reads the native actuator declarations without importing IsaacLab and
declares all six shared override fields: initial joint positions, stiffness,
damping, armature, effort limits and velocity limits. Gains/effort limits are
cross-checked against checkpoint metadata. Explicit deployment `actuation`
overrides retain the common field/joint precedence. Initialization overrides do
not change checkpoint observation/action offsets.

The default robot is the benchmark's G1 asset, including its configured folded
thumbs. Its meshes, link inertias and collisions differ from the upstream G1
cylinder asset. The adapter supplies native drive parameters; it does not replace
the robot asset, invent a finger actuator, or modify link inertia.

## Evaluation and validation

Use the standard navigation entrypoint and the matching follower:

```bash
python scripts/eval_navigation.py \
  --task /absolute/path/to/navigation-task --reference-route \
  --follower toppra_root --locomotion-policy g1_scalebfm_root \
  --output /absolute/path/to/new-run
```

Navigation-model evaluation uses the
same arguments with `--server` instead of `--reference-route`. A zero process exit
status does not establish navigation success: inspect `result.json`.

Completed checks cover the explicit command schema, metadata-driven offsets,
world/floor semantics, pure yaw references, endpoint clamping, initialization,
segment history preservation, STOP without extra updates, event serialization,
resource hashes, and simulation-free description. Native CPU tests compare
traced adapter outputs against the original eager wrapper using independently
constructed SciPy frame transforms, shuffled joints, evolving histories and
reset. They also check that robot initialization defaults do not replace training
offsets. These checks establish interface/inference behavior; physical task
validation is reported separately and is not inferred from numerical parity.

Physical checks on the benchmark G1 asset used CPU PhysX with Fabric, 200 Hz
physics, and 50 Hz policy updates. The 0.5 m straight segment passed, but the
following 90-degree rotation exhausted the unchanged 2,000-control-step episode
budget. Final yaw was 1.236 rad for a 1.529 rad world target: about 16.8 degrees
of residual error, outside the 10-degree tolerance. The robot remained upright.
That failed smoke did not reach the second reset or STOP checks. No completion
tolerance or reference target was adjusted to obtain a pass.
The final run includes shared reset synchronization. Its first configured-start
and first-physics-step checks passed; the turn result remained unchanged.
