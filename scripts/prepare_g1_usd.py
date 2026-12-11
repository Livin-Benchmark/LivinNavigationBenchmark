"""Build the navigation G1 USD package from the pinned upstream robot_description."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback
from xml.etree import ElementTree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot_description", type=Path, help="upstream directory containing urdf/ and meshes/")
    parser.add_argument("output", type=Path, help="new USD asset directory, normally Assets/robots/g1/usd")
    parser.add_argument("--gpu", type=int, help="physical GPU index for headless Isaac Sim")
    args = parser.parse_args()
    urdf = args.robot_description.resolve() / "urdf/g1/main.urdf"
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    mesh_files = {mesh.attrib["filename"] for mesh in ElementTree.parse(urdf).iter("mesh")}
    for name in sorted(mesh_files):
        mesh = args.robot_description / name.removeprefix("package://robot_description/")
        with mesh.open("rb") as stream:
            if stream.read(42).startswith(b"version https://git-lfs.github.com/"):
                parser.error(f"Fetch the Git LFS mesh before converting: {mesh}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from env.navigation.environment import simulation_app_kit_args
    from isaacsim import SimulationApp

    # Select the importer before Kit loads its default. This version supports
    # merging the G1's fixed joints even when their child links have mass.
    kit_args = [*simulation_app_kit_args(), "--enable", "isaacsim.asset.importer.urdf-2.4.31"]
    options = {"headless": True, "multi_gpu": False, "extra_args": kit_args}
    if args.gpu is not None:
        options.update(active_gpu=args.gpu, physics_gpu=args.gpu)
    app = SimulationApp(options)
    try:
        import omni.kit.app
        from isaaclab.sim.converters import UrdfConverter

        from env.robot_manager.robot_config.g1 import G1_CYLINDER_MODEL_12_DEX_CFG

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            work = Path(tmp)
            cfg = G1_CYLINDER_MODEL_12_DEX_CFG.spawn.replace(
                asset_path=str(urdf), usd_dir=str(work), usd_file_name="main.usd"
            )
            root_layer = Path(UrdfConverter(cfg).usd_path)
            package = work / "package"
            package.mkdir()
            root_layer.rename(package / "g1.usd")
            (work / "configuration").rename(package / "configuration")
            package.rename(output)
        print(f"Prepared {output / 'g1.usd'}", flush=True)
    except BaseException:
        # Kit's fast shutdown exits the process inside close().
        traceback.print_exc()
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
