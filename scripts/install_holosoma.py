"""Download the pinned official G1 locomotion exports, preserving their license."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "b739a6cb7b1f8b9918669f8f776edb1855bfda1a"
MODEL_DIR = "src/holosoma_inference/holosoma_inference/models/loco/g1_29dof"
FILES = {
    "fastsac_g1_29dof.onnx": "8346fd90778439395922a8c7256f24125ae84b8dea949128bac9e23c02bc7717",
    "ppo_g1_29dof.onnx": "c9d310f479c2da1e86f468de24f64e102a2a275c14eed0fa341473612d942294",
    "LICENSE": "09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b",
    "NOTICE": "d4290ed64c2edd0fce1d84e3f9dfb2881240fe534def76b8cd29ed6af683e287",
}


def write_deployment(model_path):
    """Extract the small deployment contract once, during installation."""
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    metadata = {item.key: json.loads(item.value) for item in model.metadata_props}
    record = dict(schema_version=1, source_repository="https://github.com/amazon-far/holosoma",
                  source_revision=REVISION, source_path=f"{MODEL_DIR}/{model_path.name}",
                  model=model_path.name, model_sha256=FILES[model_path.name],
                  control_dt=0.02, onnx_metadata=metadata)
    path = model_path.with_suffix(".deployment.json")
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints/holosoma")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        destination = args.output / name
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Existing file differs from the pinned release: {destination}")
        else:
            source = f"{MODEL_DIR}/{name}" if name.endswith(".onnx") else name
            url = f"https://raw.githubusercontent.com/amazon-far/holosoma/{REVISION}/{source}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
            destination.write_bytes(data)
        print(f"Verified {destination}")
        if name.endswith(".onnx"):
            write_deployment(destination)


if __name__ == "__main__":
    main()
