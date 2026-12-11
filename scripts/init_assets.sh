#!/usr/bin/env bash
set -eu

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -gt 1 || ( $# -eq 1 && ! $1 =~ ^scene_[0-9]{3}$ ) ]]; then
    echo "Usage: bash scripts/init_assets.sh [scene_NNN]" >&2
    exit 2
fi
exec python - "$root" "${HF_REPO_ID:-livin-benchmark/Livin_navigation_benchmark}" "$@" <<'PYTHON'
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

root, repo, *selection = sys.argv[1:]
if selection:
    scene = selection[0]
    tasks = f"task/navigation/*/{scene}_*"
    patterns = [f"Assets/scenes/navigation/{scene}/*", f"{tasks}/*"]
else:
    scene = "*"
    tasks = "task/navigation/*/*"
    patterns = ["Assets/scenes/navigation/*", "task/navigation/*"]
snapshot_download(repo, repo_type="dataset", local_dir=root, allow_patterns=patterns)
# The Hub can complete successfully when a filter matches zero files.
if not any(Path(root).glob(f"Assets/scenes/navigation/{scene}/scene.usdc")) or not any(
    Path(root).glob(f"{tasks}/task.json")
):
    raise SystemExit(f"Missing scene or task files for {scene} in {repo}")
PYTHON
