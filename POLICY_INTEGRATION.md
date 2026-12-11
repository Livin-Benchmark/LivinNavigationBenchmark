# Integrating a Navigation Control Policy

Use this guide when adding, modifying, or reviewing a locomotion or whole-body
control policy in the benchmark, including deployment parameters, command
interfaces, trajectory execution, and episode lifecycle. Navigation models that
produce paths from observations follow
[LivinPolicyLab CONTRIBUTING](LivinPolicyLab/CONTRIBUTING.md).

## Integration workflow

1. **Verify the upstream deployment.** Identify the source revision, checkpoint,
   license, robot model, joint order, observations, commands, action decoding,
   history, initialization, and control period. Document sources and execution
   adaptations in the adapter README. Do not infer deployment semantics from
   output dimensions or successful checkpoint loading alone.
2. **Choose the execution components.** Specify the robot asset, reference
   generation, policy command type, and required state. If existing commands
   cannot express the native input, extend the shared interfaces described below
   instead of implementing another evaluation loop inside the policy.
3. **Implement and register the adapter.** Provide `describe/create`, the inference
   lifecycle, deployment YAML, and installation instructions. Configuration must
   resolve without creating a simulator or loading model weights. Missing
   configuration must produce an explicit error.
4. **Declare parameter overrides.** Identify which robot parameters to retain or
   replace, and use the shared override interface. Effective runtime values must
   match the declaration; unspecified fields and joints must retain their defaults.
5. **Validate in layers.** Check interfaces, native inference, physical execution,
   and the standard navigation entrypoint. Report results, failures, and unrun
   checks as described below. Do not claim simulator or hardware checks that were
   not performed.
6. **Complete the deliverables.** Include reproducible commands, supported behavior,
   and actual validation scope in the README. Update code, configuration, and
   documentation together. Keep weights, upstream source checkouts, environments,
   and run logs out of Git.

## Files and registration

A new adapter has this basic structure:

```text
env/trajectory_executor/policies/<adapter>/
├── __init__.py       # describe(config), create(config, robot_info, inputs)
├── config.py         # Upstream configuration, parameter mapping, deployment validation
├── policy.py         # Model loading, native observations/actions, lifecycle
└── README.md         # Sources, installation, contracts, usage, adaptations, validation
env_cfg/trajectory_executor/locomotion_policy/<deployment>.yml
```

Register the adapter in `ADAPTERS` in the
[policy registry](env/trajectory_executor/policies/__init__.py). The deployment
YAML's `name` must match that key. One adapter can serve multiple deployment
configurations, such as model variants or control modes. `--locomotion-policy`
selects the YAML filename stem, not the Python class name.

Keep model-specific code inside the adapter. Do not add policy-name branches to
shared code. Installation may use `scripts/install_<adapter>.py` or complete manual
instructions in the adapter README. Preserve upstream LICENSE/NOTICE files and
applicable attribution, including existing installer version and hash checks.
Use the [path utilities](utils/path.py) to resolve repository-relative paths;
do not put development-machine absolute paths in public configurations.

## Description and runtime interfaces

`describe(config)` in `__init__.py` returns a
[PolicyDescription](env/trajectory_executor/policies/contract.py):

| Field | Requirement |
| --- | --- |
| `command_space` | Must match the follower's output type. Do not infer semantics from array length. |
| `robots` | Supported robot configuration names. Document differences from the training asset. |
| `joint_names` | Exact required joint names, nonempty and unique. Perform all order conversions by name. |
| `control_dt` | Deployed policy update period, in seconds. Preserve the native period unless a frequency transfer is explicitly documented and validated. |
| `robot_parameters` | Sparse parameter mapping defined below. Return `{}` when no overrides are needed. |
| `command_bounds` | Optional velocity bounds, shaped `(3, 2)`: lower/upper bounds for body-frame `vx/vy/yaw_rate`. |
| `body_names` | Names of additional rigid bodies whose poses the policy needs. |
| `scene_inputs` | Names of additional environment input providers, such as `collision_voxels`. |
| `root_reference` | Required for `root_pose_window`: model-owned future offsets in seconds and pelvis height above the task floor. |

The description stage reads deployment configuration without allocating an
inference GPU, creating a simulator, or downloading weights.
`create(config, robot_info, inputs)` imports the runtime implementation
lazily and returns a policy instance. `robot_info` provides actual joint names,
default joint positions, body names, floor height, and the control period.
Register additional scene-data providers in
[scene_inputs.py](env/trajectory_executor/scene_inputs.py); the environment creates
and injects them. Adapters must not search for a global scene or manage the
environment lifecycle themselves.

The runtime instance follows this contract:

| Member | Requirement |
| --- | --- |
| `command_space`, `control_dt` | Match `describe()`. |
| `reset(state)` | Clear episode history, caches, phase, and previous actions while retaining model resources. Return `None` or an initial joint state. |
| `command(command, state)` | Use the command and measured state to return joint targets. Do not advance physics. |
| `close()` | Release resources owned by the adapter, without closing the shared simulator or other model services. |
| `diagnostics` | Optional serializable diagnostic data. Do not overwrite shared state fields. |

Joint targets use this format:

```python
{
    "joint_names": ["left_hip_pitch_joint", "right_hip_pitch_joint"],
    "positions": [-0.3, -0.3],  # rad; same length as joint_names
    "velocities": [0.0, 0.0],   # rad/s; optional, defaults to zero
}
```

This illustrates the format, not a complete command for the whole G1 robot.
Values must be finite, and joint names must be unique and exist on the robot.
An initial state returned by `reset()` uses the same format and may include
`root_height`, in meters above the floor. The shared interface currently writes
joint position/velocity targets. Direct torque output requires an explicit command
and execution-interface extension; never encode torques in `positions`.

Shared state uses world coordinates for `xyz` and `velocity`, body coordinates
for `angular_velocity_body`, and wxyz ordering for `quaternion_wxyz`. Angles are
in radians; joint positions and velocities use rad and rad/s. Additional body
poses and world-frame angular velocities are in `state["bodies"]`; each body
provides `xyz`, `quaternion_wxyz`, and `angular_velocity`. Keep observation normalization and ordering,
previous actions, history windows, action scaling/clipping, control modes, and
action offsets inside the adapter, and verify them against the native
implementation. A local initialization-pose override does not change the action
offset used during model training.

## Trajectory planning and policy commands

Select the robot, follower, and policy independently through
[resolve_execution](env/trajectory_executor/config.py). The independent TOPPRA
reference implementation in
[references/toppra.py](env/trajectory_executor/references/toppra.py) provides poses,
velocities, and accelerations over time. The P controller is in
[path_followers/p.py](env/trajectory_executor/path_followers/p.py), and the default
geometric waypoint follower is in
[path_followers/pure_p.py](env/trajectory_executor/path_followers/pure_p.py).
Consumers that need timed pose windows can reuse the reference implementation;
velocity feedback does not require it.

The current [follower registry](env/trajectory_executor/path_followers/__init__.py)
supports:

| Combination | Command | Behavior limits |
| --- | --- | --- |
| `pure_p` / `velocity` (default) | Body-frame `[vx, vy, yaw_rate]`, in m/s and rad/s | Geometric waypoint feedback with position gain 2.0 and yaw gain 1.5, policy-aware velocity bounds, and per-control-step slew limits; no timed reference or feedforward. |
| `toppra_p` / `velocity` | Body-frame `[vx, vy, yaw_rate]`, in m/s and rad/s | TOPPRA reference velocity feedforward plus proportional pose-error correction; supports heading targets. |
| `dynamic_goal` / `point_goal` | [PointGoal](env/trajectory_executor/commands.py), a world XY target | No terminal heading control; rejects pure rotation and zero-translation paths. |
| `toppra_root` / `root_pose_window` | [RootPoseWindow](env/trajectory_executor/commands.py), world pelvis XYZ and wxyz quaternions at explicit future time offsets | Samples TOPPRA directly, including heading; does not convert the reference to velocity commands or apply P feedback. |

TOPPRA plans each new reference with zero initial and final reference velocity;
it does not zero the robot's actual velocity. Planning constraints belong to
reference generation, P gains and velocity-command limits belong to velocity
tracking, and future-window requirements belong to model deployment. Reusing
TOPPRA must not force every model to accept velocity commands.

The default pure P follower transforms observation-time poses into world
waypoints. Within each translating block it projects the base onto the path
and tracks a lookahead reference (0.1 m by default), rather than waiting for
each intermediate waypoint. By default, heading error scales the XY correction
by `max(0, cos(heading_error))²` before velocity tracking. Explicit stationary
rotations and final poses retain their heading constraints. Final XY/yaw
tolerances and the absence of a measured-speed completion condition are unchanged. Task success criteria and immediate
STOP handling are unchanged. New paths
preserve the previous velocity command and native policy state. Position/yaw
gains, bounds, slew limits, update interval, and tolerances are configured in
`env_cfg/trajectory_executor/follower/pure_p.yml`. The acceleration limits bound
changes in commanded body velocity, not the robot's measured acceleration.

Root-pose policies declare `RootReferenceRequirements` in their description and
expose the same requirements plus the actual task `floor_z` at runtime. Offsets
start at zero and increase strictly; each offset has one world XYZ position and
one unit wxyz quaternion. Initialization holds the reset XY/yaw and the declared
pelvis height above the floor. Future samples beyond the reference duration hold
the endpoint. New segments preserve policy history and physical state, and STOP
uses the shared immediate termination contract. The executor records the exact
window in each state event. Sampling schedules belong to model metadata, not to
the shared follower. See the [ScaleBFM adapter](env/trajectory_executor/policies/scalebfm/README.md).

## Flexible robot parameter overrides

Each adapter's `config.py` supplies its parameters; shared
[actuation.py](env/robot_manager/actuation.py) applies them. Do not duplicate the
application logic for each policy.

| Field | Units for the current revolute joints | Valid values |
| --- | --- | --- |
| `joint_pos` | rad | Finite |
| `stiffness` | Nm/rad | Finite and nonnegative |
| `damping` | Nm·s/rad | Finite and nonnegative |
| `armature` | kg·m² | Finite and nonnegative |
| `effort_limit` | Nm | Finite and positive |
| `velocity_limit` | rad/s | Finite and positive |

Each field maps exact joint names to values. Fields may be omitted, empty, or
limited to a subset of joints. Unspecified values retain the resolved robot
configuration/USD defaults. Unknown fields or joints, regex joint names,
booleans, and invalid numeric values raise errors. Overridden joints must belong
to `PolicyDescription.joint_names`. Use the separate description field for
`control_dt`; new adapters must not put it in `robot_parameters`.

The deployment YAML's optional `actuation` mapping has the same structure and
overrides the adapter declaration by field and joint:

```yaml
name: example                 # Register in ADAPTERS; this name is illustrative
source: third_party/example
model: checkpoints/example/policy.onnx
initialization_steps: 100
root_height: 0.76
actuation:
  stiffness:
    left_hip_pitch_joint: 40.0
  effort_limit:
    left_hip_pitch_joint: 88.0
```

The adapter interprets `source/model`; the example values are not universal robot
parameters. This example changes only the left hip pitch stiffness and effort
limit. Other values continue to use the adapter declaration or robot defaults.
Explicit YAML values take precedence over adapter declarations; values omitted
by the adapter retain robot defaults.

Overrides are applied after robot defaults resolve, before episode-state reset
and policy initialization, updating both implicit actuators and the physics
engine. Drive overrides currently support implicit actuators only. Explicit
motor models require a separate implementation and validation of internal state
and limit synchronization; do not bypass the rejection check.

`joint_pos` changes default initialization positions. Policy-specific reference
motion initialization remains active, but explicit YAML `actuation.joint_pos`
values take precedence over positions returned by policy reset. Armature is
motor rotor equivalent inertia, not rigid-body inertia. Mass, rigid-body inertia,
collision geometry, joint limits, and fixed finger poses belong to robot asset
configuration and must not change implicitly through these drive fields.

Use `env.robot_manager.actuation.resolved_actuation(robot)` to inspect the effective
default positions, gains, armatures and effort/velocity limits after initialization.

## Timing, reset, and termination

[TrajectoryExecutor](env/trajectory_executor/trajectory_executor.py) owns physics
advancement, budgets, task termination, and recording. Current
[timing.py](env/trajectory_executor/timing.py) fixes physics at 200 Hz:
`control_dt` must be an integer multiple of 0.005 seconds. A 50 Hz policy uses
four physics substeps per control step. The environment already advances all
substeps; the adapter must not call `sim.step()` again. Other physics frequencies
are not directly configurable yet. If a model depends on a different frequency,
validate its transfer to the current frequency or first extend shared timing
configuration, counters, records, and tests.

Recording derives simulation timestamps and cadence from the resolved native
`control_dt`. It targets at most 10 FPS on control-step boundaries; when 0.1 s is
not an integer number of policy steps, it uses the next longer whole-step
interval and records the actual FPS. For example, 50 Hz gives 10 FPS, whereas
25 Hz gives one frame every three controls (8.333 FPS). No clock, budget counter,
or video timestamp may assume every policy runs at 50 Hz.

`initialization_steps` counts policy control steps, using the follower's
`idle(state)` command. Velocity policies receive zero velocity; point-goal
policies receive an inactive goal. Other command types must define their own
idle semantics. Reset the policy once per episode. A new path segment replaces
the reference without clearing model history or resetting physical state.
Currently, execution supports one robot in one environment and one active
navigation episode. Do not claim unvalidated multi-environment state isolation.

Episode reset restores the configured task start before policy initialization.
The shared robot manager synchronizes articulation kinematics/Fabric after its
task-pose and policy-initial-state writes, without advancing physics. Checking a
reset method call or an immediately written root pose is insufficient: verify
the first subsequent physical update does not restore the previous episode's
pose. Normal motion during standing initialization is separate from reset.

Navigation STOP fixes the terminal snapshot without another policy or physics
update. Zero-velocity commands, endpoint holding, and navigation STOP are
separate operations. Do not invent task-success, STOP, or budget rules inside
the adapter, or turn inference failures into normal stops.

## Validation and delivery

Run applicable checks with the native model/simulator interpreter from the
repository root:

```bash
POLICY_ADAPTER=example
python -m py_compile env/trajectory_executor/policies/"$POLICY_ADAPTER"/*.py
git diff --check
```

Replace `example` with the actual adapter name.

- **Interface and numerical checks:** verify input/output order, frames, action
  decoding, history updates, and reset against upstream inference or fixed input/
  output fixtures, not merely round trips through the adapter's own functions.
- **Parameter override checks:** cover individual fields/joints, untouched
  defaults, invalid requests, and repeated resets.
- **Physical execution checks:** test initialization, standing, supported
  translation/turning, segment transitions, and stopping/holding. Record the
  actual asset, physics/control periods, effective parameters, and termination
  reason. State which capabilities remain outside the validated scope.
- **Standard entrypoint checks:** use at least one compatible navigation task to
  exercise the environment, policy, executor, recording, and cleanup. A zero exit
  code does not establish task success; inspect the termination reason, errors,
  and success determination in `result.json`.

This command checks execution against a task reference route without starting a
navigation model service:

```bash
POLICY_DEPLOYMENT=g1_example
python scripts/eval_navigation.py \
  --task /absolute/path/to/task --reference-route \
  --follower pure_p --locomotion-policy "$POLICY_DEPLOYMENT" \
  --output /absolute/path/to/new-run
```

Replace `g1_example` with an actual deployment name and choose a follower matching
its command space. Select a published task from `task/navigation/`. Full
navigation-model evaluation uses `--server`, or
`--server-env` with the variable supplied by LivinPolicyLab `eval.sh`. Respect the
GPU allocation and visible-device mapping for the run. Do not hardcode a physical
GPU index in the adapter or start work on unassigned devices.

The adapter README and delivery notes must distinguish interface/numerical checks,
completed simulation runs, and successful navigation tasks. Report commands,
results, unrun checks, and limitations. Keep public integration instructions in
this guide, the root README, and adapter READMEs. Installation and execution must
not depend on local records under `docs/`, `.scratch/`, or `test_runs/`.
