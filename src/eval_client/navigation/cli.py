"""Run one navigation episode through LivinBenchmark trajectory execution and the LivinPolicyLab boundary.

--reference-route is an explicitly privileged plumbing baseline, never a model
score. --server connects an already running LivinPolicyLab WebSocket policy service.
"""

import argparse
import math
import os
from pathlib import Path
import sys
import traceback

from utils.pipeline_utils import (
    load_component_config,
    DEFAULT_EXECUTOR, DEFAULT_FOLLOWER, DEFAULT_LOCOMOTION_POLICY, DEFAULT_NAV_CAMERA,
)
from env.trajectory_executor.timing import resolve_segment_timeout
from env.trajectory_executor.trajectory_executor import validate_control_budget
from env.navigation.conditions import seed_episode, validate_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True, help="Task directory or task.json")
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-route", action="store_true")
    source.add_argument("--server")
    source.add_argument(
        "--server-env",
        metavar="NAME",
        help="Read the policy URL from an environment variable supplied by LivinPolicyLab eval.sh",
    )
    parser.add_argument(
        "--control-budget", type=int, default=None, help="Override the route-based simulation limit in control steps (0 disables it)"
    )
    parser.add_argument("--first-person-video", action="store_true", help="Record the robot’s front camera")
    parser.add_argument("--third-person-video", "--video", action="store_true", help="Record the external camera tracking the robot")
    parser.add_argument("--follower", default=DEFAULT_FOLLOWER, help="Convert a navigation path into locomotion commands (default: %(default)s)")
    parser.add_argument("--locomotion-policy", default=DEFAULT_LOCOMOTION_POLICY, help="Robot policy deployment configuration")
    parser.add_argument("--camera-config", default=DEFAULT_NAV_CAMERA, help="Benchmark camera specifications")
    parser.add_argument("--env-gpu", "--gpu", dest="env_gpu", type=int, help="CUDA and Vulkan GPU index; leave CUDA_VISIBLE_DEVICES unset so their indices agree")
    parser.add_argument("--seed", type=int, default=0, help="Episode random seed (uint32)")
    parser.add_argument("--conditions-config", type=Path, help="Episode YAML; default env_cfg/navigation/random.yml")
    args = parser.parse_args(argv)
    try:
        validate_seed(args.seed)
        args.segment_timeout = resolve_segment_timeout(None if args.reference_route else [])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.env_gpu is not None and (args.env_gpu < 0 or os.environ.get("CUDA_VISIBLE_DEVICES")):
        parser.error("--env-gpu requires a nonnegative index and CUDA_VISIBLE_DEVICES unset")
    try:
        budgets = load_component_config("trajectory_executor", DEFAULT_EXECUTOR)
        args.wall_time_multiplier = budgets.get("wall_time_multiplier")
        if type(args.wall_time_multiplier) not in (float, int) or not math.isfinite(args.wall_time_multiplier) or args.wall_time_multiplier <= 0:
            raise ValueError("wall_time_multiplier must be finite and positive")
        args.seconds_per_meter = budgets.get("seconds_per_meter")
        if args.control_budget in (None, 0):
            rate = args.seconds_per_meter
            if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
                raise ValueError("seconds_per_meter must be finite and positive")
        else:
            validate_control_budget(args.control_budget)
    except ValueError as exc:
        parser.error(str(exc))
    if args.server_env is not None:
        args.server = os.environ.get(args.server_env)
        if not args.server or not args.server.strip():
            parser.error(f"Policy URL environment variable is empty: {args.server_env}")
    elif args.server is not None and not args.server.strip():
        parser.error("--server requires a nonempty policy URL")
    return args


def main():
    args = parse_args()
    from .runner import run_episode

    seed_episode(args.seed)
    return run_episode(args)


def run_cli():
    """Exit only after main's resource cleanup and report writes have finished."""
    code = 0
    try:
        main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        # Unlike interpreter finalization, this cannot resurrect Kit wrappers
        # after shutdown_and_release_framework has unloaded their libraries.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                code = 1
        os._exit(code)
