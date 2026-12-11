# Click-and-Traverse (CAT)

`g1_cat` exposes the released generalist-v1 locomotion model as a world-frame
point-goal policy. Select the `dynamic_goal` follower, which turns a navigation
route into a nearby goal. `toppra_p` produces velocity commands and is incompatible
with CAT. This adapter does not implement terminal heading or pure rotation.

## Sources and installation

Source: [GalaxyGeneralRobotics/Click-and-Traverse](https://github.com/GalaxyGeneralRobotics/Click-and-Traverse/tree/866ba392f1c1e84b92ad75fa66550f26e8af8e48),
revision `866ba392f1c1e84b92ad75fa66550f26e8af8e48`. Native observation/action and
phase behavior comes from `cat_ppo/envs/g1/play_cat.py`; live field construction
uses `deploy/gx_loco_deploy/policies/g1_cat/pf.py`. Deployment constants and the
native `data/assets/unitree_g1/g1_mjx_feetonly_torque.xml` supply joint defaults,
drives, site offsets, torque limits, and rotor inertia.

The source's [Apache-2.0 license](LICENSE) is preserved. Keep the complete upstream
source license/attribution, including the MuJoCo Playground attribution in its
constants. Weights are from the author's
[Hugging Face release](https://huggingface.co/Axian12138/Click-and-Traverse/tree/46ce4b57ba0639168d51741b661ff62f7ce6f045),
revision `46ce4b57ba0639168d51741b661ff62f7ce6f045`; retain the release's model card
with downloaded weights. Its model-card license metadata declares Apache-2.0.

From the benchmark root, these commands populate fresh directories. Do not
replace an existing modified source checkout.

```bash
git clone https://github.com/GalaxyGeneralRobotics/Click-and-Traverse.git third_party/cat
git -C third_party/cat checkout --detach 866ba392f1c1e84b92ad75fa66550f26e8af8e48
mkdir -p checkpoints/cat
curl --fail --location 'https://huggingface.co/Axian12138/Click-and-Traverse/resolve/46ce4b57ba0639168d51741b661ff62f7ce6f045/logs_v1/generalist_v1/checkpoints/005033164800/policy.onnx' -o checkpoints/cat/policy.onnx
curl --fail --location 'https://huggingface.co/Axian12138/Click-and-Traverse/resolve/46ce4b57ba0639168d51741b661ff62f7ce6f045/logs_v1/generalist_v1/checkpoints/config.json' -o checkpoints/cat/config.json
curl --fail --location 'https://huggingface.co/Axian12138/Click-and-Traverse/resolve/46ce4b57ba0639168d51741b661ff62f7ce6f045/README.md' -o checkpoints/cat/MODEL_CARD.md
sha256sum checkpoints/cat/policy.onnx checkpoints/cat/config.json
python -m pip install -r env/trajectory_executor/policies/cat/requirements.txt
```

Expected SHA-256:

| File | SHA-256 |
| --- | --- |
| `policy.onnx` | `17372d1d7b1c6759a2eb2eea09b9589f55746def198d744517efd05ac8665f62` |
| `config.json` | `0e38cac262a3c1c95bacdf859193340056fef53b8d2f8414293789cee5d45d2d` |

Use the benchmark's native simulator Python. Runtime needs NumPy, SciPy,
Matplotlib, ONNX Runtime, and pinned `scikit-fmm==2025.6.23`. A checked environment
used NumPy 1.26.4, SciPy 1.15.3, Matplotlib 3.10.3, and ONNX Runtime 1.23.2. The
adapter requests CPU ONNX inference with one intra/inter-op thread. It imports
selected upstream deployment modules, not the JAX training environment. Weights,
source checkouts and environments remain outside Git. Installation/runtime do
not depend on previous local experiments or precomputed scene field files.
If the native environment lacks these dependencies, install the checked versions
without replacing the simulator's PyTorch/CUDA stack:

```bash
python -m pip install 'scipy==1.15.3' 'matplotlib==3.10.3' 'onnxruntime==1.23.2'
```

## Inputs, state, and timing

`describe()` declares `point_goal`, all 29 G1 body joint names, additional body
poses for eleven native sites, and the shared `collision_voxels` provider.
Commands are `PointGoal(xy, active)` in world meters. An inactive goal produces
no guidance; it is not the benchmark's terminal STOP action.

The model updates at **50 Hz**, with `control_dt=0.02` from the checkpoint config.
The released player uses **500 Hz MuJoCo physics** (`sim_dt=0.002`, ten substeps).
The benchmark uses **200 Hz PhysX** (`0.005`, four substeps). Policy frequency and
phase/history timing remain 50 Hz, but physical transfer to 200 Hz is an explicit
adaptation requiring simulation validation; model loading or CPU parity alone
cannot validate it. The adapter owns no simulation loop.

The 162-value observation contains pelvis gyro/projected gravity, 23 measured
joint offsets and velocities, previous 12 actions, 12 accumulated leg targets,
movement flag, projected planar command, foot height, gait phase, and guidance/
barrier/distance samples at eleven body sites. Joint mapping uses names. A
12-value network action increments the previous leg position targets by the
native `action_scale`; native soft joint limits clip those targets. The other
17 joints hold the native waist/arm defaults. There is no velocity command API
and no fabricated yaw-rate output.

The adapter preserves the released player's phase transition and delayed stopping
logic. The first observation uses the unnormalized initial fields; later ones
apply the native moving/standing normalization. New goals/field refreshes affect
the following policy observation, while robot state and accumulated targets
persist between path segments. `reset()` clears gait, previous actions, targets,
and fields; ONNX resources are retained. `close()` releases policy resources.

## Scene and robot adaptations

The environment supplies collision occupancy and body poses. The adapter builds
the native fast-marching field on a moving 4 cm grid around the actual robot;
`field_update_dt=0.2` refreshes it every ten policy updates, and a changed goal
triggers an update. This replaces the released player's precomputed scene fields.
The native hardware pipeline removes ground points before building its obstacle
map (`deploy/scripts/exp_dis_pf/filter_ground.py`). The adapter applies the same
height rule to voxel centers: `ground_filter_height=0.10` rejects centers below
`floor_z + 0.10` meters. This affects policy input only; shared collision queries
and physical contacts remain intact. Low objects below this height are also
omitted from the policy's field. Set this height to `0.0` to retain objects above
the known floor plane. The benchmark supplies a horizontal `floor_z`; sloping or
local support-plane estimation is not implemented here.

An empty filtered map is valid. Following native `octomap_bridge.py`, two distant
top-corner voxels serve as numerical seeds for the fast-marching helpers. They
exist only in the policy field, and nearby robot observations clip their distance
to 0.5 m and suppress their barrier vectors. They do not create physical geometry.
Goals must be within the local field and have free seed voxels. Other field
failures raise an execution error rather than a fabricated stop or success.

`config.py` declares native joint positions, PD gains, rotor armatures and torque
limits. Hip-pitch limits are 88 Nm and armatures are 0.01017752004 kg·m², rather
than the shared robot defaults. Unspecified velocity limits retain robot
configuration values. Sparse YAML `actuation` entries override individual
fields/joints as defined in
[POLICY_INTEGRATION.md](../../../../POLICY_INTEGRATION.md). `actuation.joint_pos`
changes initialization, not learned action offsets or the native persistent
waist/arm hold targets.

The selected robot remains the benchmark's G1 USD with folded fixed thumbs, not
the native feet-only MuJoCo collision model. Body inertias, collision geometry,
passive friction/damping, contact solver, and implicit PhysX drives can differ.
The native player's explicit PD torque computation is represented by shared
position targets with native gains/limits; this is not exact simulator dynamics
parity. The fixed fingers are not additional action dimensions.

## Validation and use

```bash
python scripts/eval_navigation.py --task /absolute/path/to/submitted-task \
  --reference-route --follower dynamic_goal --locomotion-policy g1_cat \
  --output /absolute/path/to/new-run
```

The native CPU tests compare field sampling, observation layout, phase updates,
and incremental target decoding with functions loaded from the pinned player,
including changing joint order, commands and stop transitions. They use the real
ONNX model when installed; missing source/model dependencies are explicit skips.
Ground-field regressions compare empty-map observations with the actual native
fallback and check preservation of above-ground obstacles at a nonzero world
floor height.
They do not run MuJoCo/Isaac physics or establish navigation quality. Real simulator
checks at the current 200 Hz physics rate verified all 145 declared drive values
against effective `robot_parameters.json`.

With native ground filtering and shared reset synchronization restored, the
Isaac smoke completed its first 0.5 m segment and immediate STOP in 135 control
steps. The final XY position was approximately `(0.4027, -0.0191)`, inside the
unchanged 0.1 m endpoint region, with an upright score of 0.9995. Both episode
resets restored the configured physical start before policy initialization;
their first physical steps showed only 0.245 mm of gravity-driven vertical motion.

The complete two-episode smoke still **failed**: its second multi-waypoint segment
exhausted 2,000 control steps while upright, ending near `(0.2331, 0.1568)` for a
target of `(0.3, 0.3)`, about 0.158 m away. The second STOP assertion was therefore
not reached. Native numerical parity, first-segment/STOP execution, physical reset,
and short standard-entrypoint execution are established; reliable endpoint
tracking across these paths is not. A budget-completed short trial is not a
successful navigation task.

A CPU differential experiment with the official MuJoCo asset isolated the field
preprocessing issue. With a fixed field, treating the support floor as a
navigation obstacle caused circling at both native 500 Hz and benchmark 200 Hz
physics; closest approaches were 0.290 m and 0.278 m. Native ground rejection
removed the circling, bringing the robot to approximately 0.13 m. Running the
complete updated adapter with its live 0.2 s field refresh reached the unchanged
0.1 m endpoint region at 2.84 simulated seconds (closest 0.092 m). The native
command deadband remains 0.2 m/s, followed by a 50-policy-step gait stopping delay;
there is no universal geometric stopping distance. No shared completion threshold
is relaxed.
