"""Capture the current physics state without advancing simulation time.

A change in the global SDG dispatcher clock does not prove that a render product
contains the latest pose. With tiled RGB/depth in Isaac Sim 5.1 it can deliver the
previous pose even with synchronous Kit rendering enabled. Replicator's native
step schedules a capture and waits for that scheduled frame, rather than merely
waiting for any dispatcher update.
"""

from contextlib import nullcontext

# Retain synchronous Kit rendering for the physics loop and other render users.
ZERO_DELAY_KIT_SETTINGS = {
    "/app/updateOrder/checkForHydraRenderComplete": "1000",
    "/app/renderer/waitIdle": "true",
    "/app/hydraEngine/waitIdle": "true",
}


def _capture_frame(env, *, subframes):
    import omni.replicator.core as rep

    simulation = env.sim.sim
    before = simulation.current_time
    # Replicator updates Kit directly, so flush articulation/Fabric transforms
    # first, as Isaac Lab's SimulationContext.render() normally does.
    simulation.forward()
    rep.orchestrator.step(
        delta_time=0.0, rt_subframes=subframes, pause_timeline=False, wait_for_render=True
    )
    if simulation.current_time != before:
        raise RuntimeError("Capture advanced physics")


def _render_request(env, env_ids):
    manager = getattr(env, "capture_manager", None)
    if manager is not None and getattr(manager, "render_per_env", False) is True:
        return manager.render_request(env_ids)
    return nullcontext()


def warm_up_cameras(env) -> int:
    """Warm materials at fixed physics time before recording or model input."""
    subframes = 4
    with _render_request(env, None):
        _capture_frame(env, subframes=subframes)
    return subframes


def zero_delay_kit_args() -> str:
    """Kit command-line overrides for the zero-delay render settings."""
    return " ".join(f"--{key}={value}" for key, value in ZERO_DELAY_KIT_SETTINGS.items())


def add_zero_delay_kit_args(args) -> None:
    """Append the zero-delay overrides to an ``AppLauncher`` argparse namespace.

    Must run before ``AppLauncher(args)``; the update-order setting is read at
    startup and cannot be changed afterwards.
    """
    current = getattr(args, "kit_args", None) or ""
    missing = [
        f"--{key}={value}"
        for key, value in ZERO_DELAY_KIT_SETTINGS.items()
        if f"--{key}=" not in current
    ]
    if missing:
        args.kit_args = (current + " " + " ".join(missing)).strip()


def wait_for_latest_cameras(env, min_passes: int = 1, *, env_ids=None) -> int:
    """Capture and wait for current frames, returning the number of captures.

    Unlike startup warmup, each capture requests just one RTX subframe. The
    native frame fence decides how many Kit updates are needed for completion.
    """
    passes = max(1, int(min_passes))
    with _render_request(env, env_ids):
        for _ in range(passes):
            _capture_frame(env, subframes=1)
    return passes
