#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-run}" != run || $# -gt 1 ]]; then
    echo "Usage: bash docker/smoke_docker.sh run" >&2
    exit 2
fi
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${LIVIN_IMAGE:-livinbenchmark:cuda12.8}"
BUILD_ARGS=()
resolve_build_args() {
    CN_MIRRORS="${LIVIN_CN_MIRRORS:-auto}"
    if [[ "${CN_MIRRORS}" == "auto" ]]; then
        if curl -fsS --connect-timeout 8 https://download.docker.com/linux/ubuntu/gpg -o /dev/null 2>/dev/null; then
            CN_MIRRORS=0
        else
            CN_MIRRORS=1
        fi
    fi
    if [[ "${CN_MIRRORS}" == "1" ]]; then
        BUILD_ARGS=(
            --build-arg "UBUNTU_MIRROR=${LIVIN_UBUNTU_MIRROR:-mirrors.tuna.tsinghua.edu.cn}"
            --build-arg "PIP_INDEX_URL=${LIVIN_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
            --build-arg "MINICONDA_URL=${LIVIN_MINICONDA_URL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh}"
            --build-arg "CONDA_CHANNEL_MIRROR=${LIVIN_CONDA_CHANNEL_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/anaconda}"
        )
    fi
}

if [[ "${LIVIN_SKIP_BUILD:-0}" != 1 ]]; then
    resolve_build_args
    docker build "${BUILD_ARGS[@]}" -t "$IMAGE" "$ROOT_DIR"
fi

docker run --rm "$IMAGE" python scripts/eval_navigation.py --help
docker run --rm "$IMAGE" python -c '
from src.eval_client.navigation import runner
from client_server.ws.model_client import WsModelClient
from env.navigation.conditions import load_conditions, parse_conditions
from env.navigation.environment import build_config
import onnxruntime
assert "CPUExecutionProvider" in onnxruntime.get_available_providers()
parse_conditions(load_conditions())
build_config()
runner.policy_deploy({"policy_name": "LightNav"})
'
echo "Navigation CLI, default configuration, ONNX Runtime CPU provider, policy client and LightNav adapter loaded."
