"""Install the pinned Unitree RL Lab G1 29-DOF velocity export."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
REPOSITORY = "https://github.com/unitreerobotics/unitree_rl_lab"
POLICY_DIR = "deploy/robots/g1_29dof/config/policy/velocity/v0"
FILES = {
    "deploy.yaml": (
        f"{POLICY_DIR}/params/deploy.yaml",
        "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63",
    ),
    "policy.onnx": (
        f"{POLICY_DIR}/exported/policy.onnx",
        "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f",
    ),
    "LICENCE": ("LICENCE", "ff28cacaef7b9919a0fb905136cf4ccffba5191522bf5d024c4339932c0edc28"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints/unitree_lab")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (source, expected) in FILES.items():
        destination = args.output / name
        if destination.exists():
            data = destination.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/{REVISION}/{source}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"File differs from the pinned release: {destination}")
        if not destination.exists():
            destination.write_bytes(data)
        print(f"Verified {destination}")
    provenance = dict(
        repository=REPOSITORY,
        revision=REVISION,
        files={name: dict(source=source, sha256=digest) for name, (source, digest) in FILES.items()},
    )
    (args.output / "SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
