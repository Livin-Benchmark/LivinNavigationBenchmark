#!/usr/bin/env bash
set -e
export PIP_USER=0
export PYTHONNOUSERSITE=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CURRENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ISAACLAB_RL_FRAMEWORK="${ISAACLAB_RL_FRAMEWORK:-none}"
# ── Helpers ────────────────────────────────────────────────────────────────────
info()  { echo -e "\e[1;32m>>> $*\e[0m"; }
warn()  { echo -e "\e[1;33m>>> $*\e[0m"; }
error() { echo -e "\e[1;31m[ERROR] $*\e[0m"; exit 1; }
pip_install() {
  python -m pip install "$@"
}
ensure_torch_cuda_stack() {
  if ! python -m pip show torchaudio &>/dev/null; then
    warn "    torchaudio missing, installing PyTorch cu128 stack..."
    pip_install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
      --index-url https://download.pytorch.org/whl/cu128
  fi
}
pin_runtime_deps() {
  pip_install \
    "numpy==1.26.0" \
    "packaging==23.0" \
    "typing_extensions==4.12.2" \
    "filelock==3.13.1" \
    "websockets==12.0" \
    "click==8.1.7" \
    "psutil==5.9.8" \
    "wheel==0.45.1" \
    "starlette==0.45.3" \
    "scipy==1.15.3" \
    "warp-lang==1.11.0" \
    "onnx>=1.18,<1.22" \
    "ipython<9" \
    "virtualenv==20.30.0"
  # virtualenv 21.x pulled this in; virtualenv 20.x doesn't need it and it
  # requires filelock>=3.15.4 (conflicts with isaacsim-core's filelock==3.13.1)
  python -m pip uninstall -y python-discovery 2>/dev/null || true
}
# ── Step functions ─────────────────────────────────────────────────────────────
setup_system() {
  local missing=()
  for pkg in cmake build-essential ffmpeg; do
    dpkg -s "$pkg" &>/dev/null || missing+=("$pkg")
  done
  if [ ${#missing[@]} -gt 0 ]; then
    info "[1/6] Installing system dependencies: ${missing[*]}..."
    if [ "$(id -u)" -ne 0 ]; then
      warn "    You need sudo privileges to install system packages. Please enter your password."
      sudo apt-get update && sudo apt-get install -y "${missing[@]}"
    else
      apt-get update && apt-get install -y "${missing[@]}"
    fi
  else
    warn "[1/6] System dependencies already installed, skipping..."
  fi
}
setup_conda() {
  if ! command -v conda &>/dev/null; then
    info "[2/6] Installing Miniconda..."
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -q
    bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
    rm -f Miniconda3-latest-Linux-x86_64.sh
    "$HOME/miniconda3/bin/conda" init bash
    eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
    info "    Accepting Anaconda Terms of Service..."
    "$HOME/miniconda3/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    "$HOME/miniconda3/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
  else
    warn "[2/6] Conda already installed, skipping..."
    eval "$(conda shell.bash hook)"
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true
  fi
  if ! conda env list | grep -q "^LivinBenchmark "; then
    info "    Creating conda environment 'LivinBenchmark' (Python 3.11)..."
    conda create -n LivinBenchmark python=3.11 -y
  else
    warn "    Conda environment 'LivinBenchmark' already exists, skipping..."
  fi
  info "    Activating environment 'LivinBenchmark'..."
  source "$HOME/miniconda3/bin/activate" LivinBenchmark 2>/dev/null || conda activate LivinBenchmark
  [[ "$CONDA_DEFAULT_ENV" == "LivinBenchmark" ]] || error "Failed to activate conda environment 'LivinBenchmark'"
}
setup_base_deps() {
  info "[3/6] Installing base pip dependencies..."
  pip_install -r "$CURRENT_DIR/scripts/requirements.txt"
  # GPU-enabled wheels also provide the CPU backend used by the controllers.
  if ! python -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("onnxruntime") is None)'; then
    pip_install -r "$CURRENT_DIR/env/trajectory_executor/onnxruntime.txt"
  fi
  python -c 'import onnxruntime as ort
if "CPUExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("ONNX Runtime needs CPUExecutionProvider")'
  pip_install opencv-python-headless==4.11.0.86 pillow matplotlib "scipy==1.15.3" scikit-learn "shapely>=2,<3"
  pip_install numpy==1.26.0
}
setup_submodules() {
  cd "$CURRENT_DIR" || exit 1
  local subs=(third_party/IsaacLab LivinPolicyLab)
  info "[4/6] Checking out the recorded submodule revisions..."
  git submodule sync -- "${subs[@]}"
  git submodule update --init --progress -- "${subs[@]}"
  [ -f "LivinPolicyLab/client_server/ws/model_client.py" ] \
    || error "LivinPolicyLab init failed. Check repo access."
}
setup_isaacsim() {
  if ! python -m pip show isaacsim 2>/dev/null | grep -q "5.1.0"; then
    info "[5/6] Installing PyTorch + IsaacSim 5.1..."
    pip_install --upgrade pip
    pip_install "numpy==1.26.0" "typing_extensions==4.12.2" "filelock==3.13.1"
    pip_install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
      --index-url https://download.pytorch.org/whl/cu128
    pip_install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
    pin_runtime_deps
  else
    warn "[5/6] IsaacSim 5.1.0 already installed, skipping..."
    ensure_torch_cuda_stack
  fi
}
setup_isaaclab() {
  cd "$CURRENT_DIR" || exit 1
  if ! python -c 'from importlib.util import find_spec; from pathlib import Path
spec = find_spec("isaaclab")
expected = Path("third_party/IsaacLab/source/isaaclab/isaaclab/__init__.py").resolve()
raise SystemExit(0 if spec and spec.origin and Path(spec.origin).resolve() == expected else 1)'; then
    info "[6/6] Installing IsaacLab (rl-framework: ${ISAACLAB_RL_FRAMEWORK})..."
    cd third_party/IsaacLab || error "third_party/IsaacLab not found"
    export OMNI_KIT_ACCEPT_EULA=YES
    # isaaclab.sh calls `tabs`; fails when TERM=dumb (CI / piped shells)
    export TERM=xterm-256color
    ./isaaclab.sh --install "$ISAACLAB_RL_FRAMEWORK"
    cd "$CURRENT_DIR"
    ensure_torch_cuda_stack
    pin_runtime_deps
  else
    warn "[6/6] IsaacLab already installed, skipping..."
  fi
}
# ── Entry point ────────────────────────────────────────────────────────────────
usage() {
  echo "Usage: $0 [-i | --from <step>]"
  echo "  -i, --install          Full install (all steps)"
  echo "  --from <step>          Resume from a specific step:"
  echo "                           system | conda | base_deps | submodules | isaacsim | isaaclab"
  echo "  ISAACLAB_RL_FRAMEWORK  IsaacLab RL extras to install (default: none; use all/sb3/skrl/etc. if needed)"
  echo "  -h, --help             Show this help"
}
run_from() {
  local from="$1"
  local steps=(system conda base_deps submodules isaacsim isaaclab)
  local start=0
  local found=0
  for i in "${!steps[@]}"; do
    if [ "${steps[$i]}" == "$from" ]; then
      start=$i
      found=1
      break
    fi
  done
  [ "$found" -eq 1 ] || error "Unknown step '$from'. Valid: ${steps[*]}"
  if [ "$from" != "system" ] && [ "$from" != "conda" ]; then
    eval "$(conda shell.bash hook)" 2>/dev/null || true
    source "$HOME/miniconda3/bin/activate" LivinBenchmark 2>/dev/null || conda activate LivinBenchmark || error "Failed to activate LivinBenchmark"
  fi
  for i in "${!steps[@]}"; do
    if [ "$i" -ge "$start" ]; then
      "setup_${steps[$i]}"
    fi
  done
}
case "${1:-}" in
  -h|--help)
    usage
    ;;
  -i|--install)
    run_from system
    info "Develop environment setup completed."
    warn "Activate the environment: conda activate LivinBenchmark"
    ;;
  --from)
    [ -n "${2:-}" ] || { echo "Error: --from requires a step name"; usage; exit 1; }
    run_from "$2"
    info "Resumed from '$2' — done."
    warn "Activate the environment: conda activate LivinBenchmark"
    ;;
  *)
    usage
    exit 1
    ;;
esac

cd "$CURRENT_DIR" || exit
