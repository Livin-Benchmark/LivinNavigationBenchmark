"""Run one navigation episode and manage its simulator and policy resources."""

import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "LivinPolicyLab")]

from env.camera_manager.capture.render_sync import wait_for_latest_cameras, warm_up_cameras
from LivinPolicyLab.utils.observation_config import policy_observations
from env.navigation.cameras import camera_config_from_views
from env.navigation.conditions import load_conditions, resolve_conditions
from env.navigation.environment import (
    assemble_config, create_environment, disable_unused_physics_sensors,
    simulation_app_kit_args,
)
from env.navigation.episode import NavigationEpisode
from env.navigation.falls import FallMonitor, PROTOCOL_VERSION
from env.navigation.scoring.metrics import NDTW_DISTANCE_SCALE_M, RESAMPLE_SPACING_M, reference_from_spawn
from env.navigation.scoring.online_scoring import score_episode
from env.navigation.tasks import load_inputs, navigation_budget
from env.observation_manager.obs_manager import NavigationObservations
from env.scene_manager.task_scene import apply_episode_layout, episode_scene_assets
from src.eval_client.transport import patch_websockets_proxy_compat
from utils.pointnav import arrival_events
from utils.task_metadata import public_metadata

from .cli import run_cli
from .deployment import policy_deploy, run_policy_episode
from .recording import EpisodeRecorder, persist_episode_result


def build_episode_config(args, task, *, observations):
    """Apply the episode's policy, seed and GPU choices to the component config."""
    cameras = camera_config_from_views(observations["cameras"], args.camera_config)
    config = assemble_config(cameras, args.follower, args.locomotion_policy, args.seed)
    if (args.reference_route and task.get("task_type") == "pointnav"
            and config.locomotion_policy.name == "cat"):
        # Only the privileged GT + CAT baseline uses native standing to
        # finish its final goal. Model actions and GROOT keep their contract.
        config.follower.setdefault("terminal_arc_m", 0.3)
    gpu = args.env_gpu or 0
    if args.env_gpu is not None:
        config.locomotion_policy.device = f"cuda:{gpu}"
    gpu_assignment = dict(
        renderer_index=gpu, physics_index=gpu,
        policy_device=config.locomotion_policy.get("device"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    return config, gpu_assignment


def close_resources(**resources):
    """Attempt every cleanup even if an earlier resource fails to close."""
    errors = []
    for name, resource in resources.items():
        if resource is not None:
            try:
                resource.close()
            except Exception as exc:
                errors.append(dict(resource=name, error=f"{type(exc).__name__}: {exc}"))
    return errors


def mark_contact_statistics_unavailable(report, reason):
    """Invalidate archived counts even when their monitor has already closed."""
    reasons = list(report.get('collision_unavailable_reasons', []))
    if reason not in reasons:
        reasons.append(reason)
    report.update(collision_count=None, collision_counts_by_link=None,
                  collision_status='unavailable', collision_unavailable_reasons=reasons)


def finalize_contacts(report, env, *, pending_error=False):
    """Contact/log failures must not bypass environment and application cleanup."""
    monitor = getattr(env, 'contact_monitor', None)
    if monitor is None:
        return []
    try:
        if pending_error:
            monitor.invalidate('episode_runtime_error')
        report.update(monitor.finish_episode())
        # Scoring/video failures may occur after the contact snapshot froze.
        if pending_error:
            mark_contact_statistics_unavailable(report, 'episode_runtime_error')
        return []
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        report.update(collision_count=None, collision_counts_by_link=None, collision_status='unavailable',
                      collision_unavailable_reasons=['contact_finalization_failed:' + error])
        return [dict(resource='contact_monitor', error=error)]


def run_episode(args):
    args.output.mkdir(parents=True, exist_ok=False)
    task = {}
    recorder = app = env = client = None
    cleanup_errors = []
    report = dict(
        seed=args.seed,
        runtime_completed=False,
        checks_passed=False,
        task_success=None,
        protocol_version=PROTOCOL_VERSION,
        policy="reference_route" if args.reference_route else args.server,
        collision_count=None,
        collision_counts_by_link=None,
        collision_status="unavailable",
        collision_unavailable_reasons=["environment_not_initialized"],
        ik_reachable=None,
        task_selection=dict(task_file=str(Path(args.task).resolve())),
        task_id=None,
        termination_reason=None,
        cleanup_completed=False,
        episode_conditions=None,
        metric_parameters=dict(resample_spacing_m=RESAMPLE_SPACING_M, distance_scale_m=NDTW_DISTANCE_SCALE_M,
                               reference_grid_source="composed_initial_usd"),
        budget=dict(unit="control_step", limit=args.control_budget, wall_seconds=None),
    )
    if args.segment_timeout is not None:
        report["budget"]["segment_timeout_speeds"] = args.segment_timeout
        report["protocol_version"] += "-segment-timeout-v2"
    started = time.monotonic()
    wall_breakdown = dict(setup_seconds=0.0, observation_seconds=0.0,
                          model_rpc_seconds=0.0, action_execution_seconds=0.0)
    executor = None
    episode = None
    fall_monitor = None

    def persist_result():
        persist_episode_result(args.output, report, pointnav=task.get('task_type') == 'pointnav',
                               reference_route=args.reference_route, cleanup_errors=cleanup_errors)

    stage = "load_task"
    try:
        persist_result()
        task, reference, selection = load_inputs(args.task)
        report.update(task_id=task["task_id"], task_selection=selection)
        task_dir = Path(selection["source"])
        stage = "prepare_conditions"
        conditions = resolve_conditions(task, args.seed, load_conditions(args.conditions_config))
        stage = "resolve_scene"
        assets, layout = episode_scene_assets(task, selection)
        conditions["assets"] = assets
        report["episode_conditions"] = conditions
        stage = "open_recorder"
        recorder = EpisodeRecorder(args.output)
        observations = {"cameras": {"front": {"fields": ["color"]}}}
        deploy = None
        requested_goal = False
        if not args.reference_route:
            stage = "connect_policy"
            from client_server.ws.model_client import WsModelClient

            patch_websockets_proxy_compat()
            client = WsModelClient(
                url=args.server,
                evaluation_id=args.output.name,
                trial_id=task["task_id"],
                action_case_id=task["task_id"],
                repeat_index=conditions["identity"]["repeat_index"],
                request_timeout_s=300.0,
                max_connect_attempts=1,
            )
            observations = policy_observations(client.server_info)
            requested_goal = 'pointgoal' in observations.get('task', ())
            if requested_goal != (task.get('task_type') == 'pointnav'):
                raise ValueError('PointNav requires a policy declaring observations.task: [pointgoal]; '
                                 'pointgoal cannot be exposed to language-navigation policies')
            deploy = policy_deploy(client.server_info)
            report["policy_name"] = client.server_info["policy_name"]
            if hasattr(deploy, "load_config"):
                _, policy_config = deploy.load_config()
                if policy_config.get("geometry_backend") == "collision":
                    report.update(privileged_geometry=True, geometry_backend="local_collision_geometry_astar",
                                  geometry_radius_m=3.0)
            report["deploy_entrypoint"] = deploy.__name__ + ".eval_one_episode"
        stage = "build_config"
        config, gpu = build_episode_config(args, task, observations=observations)
        report["gpu"] = gpu
        stage = "start_simulation"
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "active_gpu": gpu["renderer_index"],
                             "physics_gpu": gpu["physics_index"], "multi_gpu": False,
                             "fast_shutdown": True, "extra_args": simulation_app_kit_args()})
        import carb.settings
        import omni.kit.app

        report['disabled_unused_extensions'] = disable_unused_physics_sensors(
            omni.kit.app.get_app().get_extension_manager())
        report['fast_shutdown'] = True

        carb.settings.get_settings().set_bool("/isaaclab/render/offscreen", True)
        carb.settings.get_settings().set_bool("/isaaclab/render/rtx_sensors", True)

        # The simulator's USD bindings become available after SimulationApp starts.
        stage = "apply_layout"
        apply_episode_layout(assets, layout, args.output, scene_id=task.get("scene") or task.get("scene_id"))
        stage = "reset_environment"
        env = create_environment(config, app, task_data=task, conditions=conditions,
                                 spawn_config=conditions["config"]["position_randomization"],
                                 scene_path=assets["scene_path"], lighting_path=assets["lighting_path"],
                                 video_enabled=args.third_person_video, scene_queries=getattr(deploy, "REQUIRES_SCENE_QUERIES", False))
        env.reset(seed=args.seed)
        report["physics_backend"] = dict(device=str(env.device),
                                         gpu_override=env.physics_interface.get_overwrite_gpu_setting(),
                                         contact_monitor=type(env.contact_monitor).__name__)
        conditions["initial_state"] = env.trajectory_executor.state()
        metric_reference = reference.get("sparse_points_xyz", [])
        if task.get("task_type") != "pointnav" and metric_reference and conditions.get("position") is not None:
            metric_reference = reference_from_spawn(metric_reference, conditions["position"]["resolved_xy"],
                                                    task["start_xy"])
            report["metric_parameters"].update(reference_convention="sampled_start_to_authored_route_v1",
                                               recomputed_shortest_path=False)
        stage = "initialize_observations"
        obs_manager = NavigationObservations(env)
        control = env.trajectory_executor
        report["timing"] = dict(control_dt=control.control_dt, physics_dt=control.physics_dt)
        report["budget"].update(navigation_budget(reference, control_dt=control.control_dt,
                                                 seconds_per_meter=args.seconds_per_meter, override=args.control_budget,
                                                 wall_time_multiplier=args.wall_time_multiplier))
        persist_result()
        recorder.start_episode(env, control.step_count, control.state(), first_person=args.first_person_video,
                               third_person=args.third_person_video, camera_config=args.camera_config)
        wait_for_latest_cameras(env, env_ids=[0])
        report["camera_warmup"] = dict(rt_subframes=warm_up_cameras(env))
        fall_monitor = FallMonitor(task['floor_z'], config=config.trajectory_executor.get('fall_detection'))
        env.navigation_fall_monitor = fall_monitor

        def record_step(event):
            if event["event"] in ("episode_start", "state"):
                fall_monitor(event["state"])
            recorder.record(event)

        env.start_navigation_episode(
            terminal_events=lambda state: (["fall"] if fall_monitor.fallen else [])
                                          + arrival_events(task, state, requested_goal),
            obstacle_contacts=env.contact_monitor.active_obstacles if deploy is not None else None,
            record=record_step,
            control_budget=report["budget"]["limit"],
            wall_budget=report["budget"]["wall_seconds"],
            segment_timeout_speeds=args.segment_timeout,
        )
        executor = env.trajectory_executor
        wall_breakdown["setup_seconds"] = time.monotonic() - started

        episode = NavigationEpisode(env, obs_manager, recorder, wall_breakdown,
                                    state_fields=observations.get("state", ()), seed=args.seed,
                                    task_fields=observations.get("task", ()), task_dir=task_dir)
        env.contact_monitor.start_episode(time=env.sim.sim.current_time,
                                          physics_step=env.sim._sim_step_counter)
        stage = "execute_episode"
        if deploy is not None:
            run_policy_episode(deploy, episode, client)
        elif task.get('task_type') == 'pointnav':
            from utils.pointnav import run_reference
            run_reference(episode, reference)
        else:
            from env.navigation.stages import run_current_reference
            run_current_reference(episode)
        report.update(env.contact_monitor.finish_episode())
        report.update(
            runtime_completed=True,
            termination_reason=executor.result["event"],
            collision_reobservations=executor.collision_stuck.total_retries if executor.collision_stuck else 0,
            decisions=episode.decisions,
            control_steps=executor.control_steps,
            physics_steps=executor.physical_steps,
            final_state=control.state(),
            unvalidated=["contact_collision_count", "fall_threshold_calibration", "ik_reference", "reference_route_acceptance"],
        )
        if episode.progress is not None:
            report.update(episode.progress.summary())
        stage = "score_episode"
        scores = score_episode(task, task_dir, recorder.actual, metric_reference,
                               report['termination_reason'], report['final_state'],
                               scene_path=assets['scene_path'], fall_active=fall_monitor.summary()['fall_active'],
                               completed_prefix=report.get('completed_prefix', 0),
                               collision_count=report['collision_count'], stage_task_success=report['task_success'],
                               stage_viewpoints=episode.progress.viewpoints if episode.progress else None)
        report.update(scores)
        report['metrics'] = {key: scores[key] for key in ('spl', 'ppl', 'ndtw') if key in scores}
        report["checks_passed"] = report["termination_reason"] != "runtime_error"
        stage = "finish_video"
        recorder.finish_video()
    except BaseException as exc:
        report.update(
            failure_stage=stage,
            error=f"{type(exc).__name__}: {exc}",
            termination_reason="runtime_error",
            runtime_completed=False,
            checks_passed=False,
        )
        raise
    finally:
        pending_error = sys.exc_info()[0] is not None
        if task.get("task_type") == "pointnav" and episode and episode.pointnav_action_guard:
            report["pointnav_small_actions"] = episode.pointnav_action_guard.summary()
        if pending_error and episode is not None and episode.progress is not None:
            report.update(episode.progress.summary())
        if fall_monitor is not None:
            report.update(fall_monitor.summary())
        if episode is not None and hasattr(episode, "_collision_provider"):
            report.update(privileged_geometry=True, geometry_backend="local_collision_geometry_astar",
                          geometry_radius_m=3.0)
        report["wall_seconds"] = time.monotonic() - started
        # Video capture is nested within setup/action execution, not additive.
        report["wall_breakdown"] = dict(wall_breakdown, video_capture_seconds=recorder.video_wall_seconds if recorder else 0.0,
                                       video_capture_is_nested=True)
        if executor is not None:
            report.update(control_steps=executor.control_steps, physics_steps=executor.physical_steps)
        cleanup_errors.extend(finalize_contacts(report, env, pending_error=pending_error))
        persist_result()
        cleanup_errors.extend(close_resources(recorder=recorder, client=client, env=env))
        # Kit unloads native extension libraries. Cyclic collection of their
        # Python wrappers after that point can call unloaded native code.
        # The CLI exits explicitly after persisting the final cleanup result.
        if app is not None:
            gc.disable()
        report["cleanup_completed"] = not cleanup_errors
        if cleanup_errors:
            mark_contact_statistics_unavailable(report, 'episode_runtime_error')
            report.update(
                cleanup_errors=cleanup_errors,
                termination_reason="runtime_error",
                runtime_completed=False,
                checks_passed=False,
            )
            report.setdefault("failure_stage", "cleanup")
            report.setdefault("error", f"Resource cleanup failed: {cleanup_errors}")
        persist_result()
        if cleanup_errors and report["cleanup_completed"]:
            # A failed final replace leaves the provisional file on disk.
            report.update(cleanup_completed=False, valid_metric_sample=False)
            if not pending_error:
                raise OSError(cleanup_errors[-1]["error"])
        print(json.dumps(public_metadata(report), ensure_ascii=False), flush=True)
        if cleanup_errors and not pending_error:
            raise RuntimeError(report.get("error", f"Resource cleanup failed: {cleanup_errors}"))


if __name__ == "__main__":
    run_cli()
