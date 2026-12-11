# LivinBenchmark navigation simulator image

From the repository root, initialize the submodules, build the simulator image and check the CLI, default configuration, CPU provider for ONNX Runtime, policy client and LightNav adapter.

```bash
git submodule update --init -- third_party/IsaacLab LivinPolicyLab
bash docker/smoke_docker.sh run
```

For a two-step reference episode, prepare the scene, task, G1 robot and GR00T controller listed in the [root README](../README.md). Mount their files at the repository paths used inside the container. Any symlink in a mounted directory must also resolve inside the container.

```bash
RUNS="$(mktemp -d)"
docker run --rm --gpus all --ipc host \
  -v "$PWD/Assets:/workspace/LivinBenchmark/Assets:ro" \
  -v "$PWD/task/navigation:/workspace/LivinBenchmark/task/navigation:ro" \
  -v "$PWD/third_party/groot_wbc:/workspace/LivinBenchmark/third_party/groot_wbc:ro" \
  -v "$PWD/checkpoints/groot_wbc:/workspace/LivinBenchmark/checkpoints/groot_wbc:ro" \
  -v "$RUNS:/runs" livinbenchmark:cuda12.8 python scripts/eval_navigation.py \
  --task task/navigation/if/scene_001_IF_001 --reference-route --control-budget 2 --output /runs/first
```

The host result is `$RUNS/first/result.json`. To evaluate an external model service, use `--network host` and replace the reference-route and budget flags with `--server "$POLICY_SERVER_URL"`.
