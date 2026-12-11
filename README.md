<p align="center">
  <a href="https://livin-benchmark.github.io/"><img src="docs/images/livin-title.webp" width="900" alt="LIVIN spelled out with furniture, household objects and robots"></a>
</p>

<h1 align="center">LivinBenchmark</h1>

<p align="center">
  Benchmarking Spatial and Embodied Intelligence<br>
  in Digital Twins of Lived-In Homes
</p>

<p align="center">
  <a href="https://livin-benchmark.github.io/">Project website</a> ·
  <a href="https://arxiv.org/abs/2610.12069">Paper</a> ·
  <a href="https://huggingface.co/datasets/livin-benchmark/Livin_navigation_benchmark">Navigation dataset</a> ·
  <a href="https://livin-benchmark.github.io/#benchmark-navigation">Navigation demos</a>
</p>

## Overview

How well can a humanoid follow directions, find an object, or reach a coordinate in a lived-in home? LivinBenchmark evaluates these abilities with a Unitree G1 in Isaac Sim. A policy receives observations through LivinPolicyLab and returns a trajectory or a STOP action. The benchmark scores the robot’s measured motion.

The navigation dataset contains **30 digital twins of homes and 690 tasks**. Each home has five instruction-following tasks, five ObjectNav tasks, three Multi-ObjectNav tasks and ten PointNav tasks.

| Task | What the robot must do | Episodes |
| --- | --- | ---: |
| Instruction following (`if`) | Follow the route instruction and stop inside or on the boundary of the designated goal region. | 150 |
| ObjectNav (`objnav`) | Find the described object and stop within 0.10 m in XY of any eligible viewpoint. | 150 |
| Multi-ObjectNav (`multiobjnav`) | Visit the targets in order, stopping within 0.10 m in XY of an eligible viewpoint for each target. | 90 |
| PointNav (`pointnav`) | Move within 0.30 m in XY of the goal with measured 3D speed below 0.30 m/s. | 300 |

## Installation

From the repository root on a Linux machine with an NVIDIA GPU and access to the LivinPolicyLab submodule, install the simulator environment.

```bash
bash scripts/install.sh -i
conda activate LivinBenchmark
```

Then download the locomotion checkpoints and build the G1 robot asset using the [G1 and GR00T-WBC setup guide](env/trajectory_executor/policies/groot_wbc/README.md#sources-and-installation). A [Docker setup](docker/README.md) is also available.

## Quick start

### Download one home

The example below uses `scene_001`. Download the scene and its 23 tasks into `Assets/scenes/navigation/` and `task/navigation/`.

```bash
bash scripts/init_assets.sh scene_001
```

### Run one episode

Run LightNav on one instruction-following task. The policy runs in its own environment and uses the simulator Python executable for evaluation.

```bash
ROOT="$PWD"
SIM_PY="$(command -v python)"
RUNS="$(mktemp -d)"
(cd "$ROOT/LivinPolicyLab" && bash policy/LightNav/install.sh)
bash "$ROOT/LivinPolicyLab/policy/LightNav/eval.sh" -- \
  "$SIM_PY" "$ROOT/scripts/eval_navigation.py" \
  --task "$ROOT/task/navigation/if/scene_001_IF_001/task.json" \
  --server-env POLICY_SERVER_URL --seed 0 --output "$RUNS/lightnav"
```

Inspect `$RUNS/lightnav/result.json` for success, metrics and the termination reason. The measured trajectory is in `trace.jsonl` alongside it. To record the run, add `--first-person-video` or `--third-person-video` to the simulator command.

To select separate devices, use `eval.sh --policy-gpu 2 --` and add `--env-gpu 5` to the simulator command. Both indices can name the same GPU.

## Batch evaluation

Download the full dataset, then evaluate LightNav on the 390 language-guided tasks and NavDP on the 300 PointNav tasks. Run these commands in the same shell as the single-episode example.

```bash
bash scripts/init_assets.sh

bash "$ROOT/LivinPolicyLab/policy/LightNav/eval.sh" -- \
  "$SIM_PY" "$ROOT/scripts/eval_navigation_batch.py" \
  --task-root "$ROOT/task/navigation" --suites if objnav multiobjnav --output "$RUNS/language" -- \
  --server-env POLICY_SERVER_URL --seed 0

(cd "$ROOT/LivinPolicyLab" && bash policy/NavDP/install.sh)
bash "$ROOT/LivinPolicyLab/policy/NavDP/eval.sh" -- \
  "$SIM_PY" "$ROOT/scripts/eval_navigation_batch.py" \
  --task-root "$ROOT/task/navigation" --suites pointnav --output "$RUNS/pointnav" -- \
  --server-env POLICY_SERVER_URL --seed 0
```

Each batch writes `summary.json` in its output directory. To evaluate your own policy, see the [policy integration guide](LivinPolicyLab/CONTRIBUTING.md).

## Evaluation and metrics

By default, the benchmark samples the start pose and lighting with `--seed 0`. Use `--conditions-config env_cfg/navigation/clean.yml` for the authored start pose and lighting. The default budget allows 20 simulation seconds per metre of authored route, rounded up to a control step. The episode wall-clock limit is five times the simulation budget.

**Success rate (SR)** is the fraction of eligible episodes that meet the task conditions above. An episode is eligible when the model run and cleanup finish and the success label is known (`valid_metric_sample=true` in `result.json`). Reference-route runs are excluded. The batch summary gives a mean and sample count for each metric.

| Metric | Interpretation |
| --- | --- |
| SPL (all suites) | A failed task scores zero. A successful task scores the shortest feasible grid path length from the measured start divided by the greater of that length and the distance traveled in XY. If the reference is unavailable for a success, SPL is omitted from the mean. |
| nDTW (instruction following) | Normalized dynamic time warping measures how closely the measured XY trajectory follows the ordered reference route. |
| Progress and PPL (Multi-ObjectNav) | Progress is the fraction of targets completed consecutively from the first target. PPL weights progress by path efficiency for that prefix, using total distance traveled. |
| Collision-free success (PointNav) | A run qualifies when it reaches the goal with zero measured collisions. A failed task scores zero. A success with unavailable collision counts is omitted from this mean. |

## Credits

LivinBenchmark uses [LivinPolicyLab](LivinPolicyLab/README.md) for policy deployment. Its shared service, WebSocket transport and RGB codec come from [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) under the [Apache-2.0 license](LivinPolicyLab/LICENSE).

## Citation

```bibtex
@article{xu2026livin,
  title={LIVIN: Benchmarking Spatial and Embodied Intelligence in Digital Twins of Lived-In Homes},
  author={Xu, Peijun and Nie, Chuansen and He, Yiyang and Bai, Yinuo and Liu, Jingyang and Shao, Kuixiang and Jiao, Yuyang and Xia, Kuanhao and Zhu, Jiayi and Yang, Zitian and others},
  journal={arXiv preprint arXiv:2610.12069},
  year={2026}
}
```
