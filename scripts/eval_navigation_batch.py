"""Run official navigation tasks sequentially, one simulator process per attempt."""

import argparse
from contextlib import suppress
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval_client.navigation.cli import parse_args as parse_episode_args
from src.eval_client.navigation.recording import completed_episode, read_episode_record, write_json

EPISODE = ROOT / "scripts/eval_navigation.py"
ATTEMPT_OVERHEAD_SECONDS = 600
SUITE_METRICS = {"if": ("ndtw",), "objnav": (), "multiobjnav": ("progress", "ppl"),
                "pointnav": ("collision_free_success",)}
SUITES = tuple(SUITE_METRICS)
METRICS = {"sr": "task_success", "spl": "spl", "ndtw": "ndtw", "progress": "progress",
           "ppl": "ppl", "collision_free_success": "collision_free_success"}
OOM = re.compile(r"^(?:[\w.]+\.)?(?:OutOfMemoryError|MemoryError)(?=:|$)"
                 r"|^(?:RuntimeError:\s*)?(?:CUDA(?: error:)? out of memory|CUDA_ERROR_OUT_OF_MEMORY)\b", re.I)


def episode_wall_seconds(result):
    budget = result.get("budget")
    wall = budget.get("wall_seconds") if isinstance(budget, dict) else None
    return wall if type(wall) in (int, float) and math.isfinite(wall) and wall > 0 else 0


def run_attempt(command, log, timeout, result_path):
    """Bound the whole simulator process, including startup, recording and shutdown."""
    with log.open("x") as stream, subprocess.Popen(
        command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
    ) as child:
        timed_out = False
        try:
            if timeout is None:
                try:
                    child.wait(timeout=ATTEMPT_OVERHEAD_SECONDS)
                except subprocess.TimeoutExpired:
                    # The child publishes its exact budget after setup, before policy execution.
                    result = read_episode_record(result_path) or {}
                    child.wait(timeout=episode_wall_seconds(result))
            else:
                child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            # A crashed or exited simulator can leave encoders and other helpers running.
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
    return child.returncode, timed_out


def failure_reason(code, result, log, *, task_id, timed_out):
    completed = completed_episode(result)
    if not timed_out and code == 0 and completed and result.get("task_id") == task_id:
        return None
    error = result.get("error")
    if isinstance(error, str) and OOM.match(error):
        return "out_of_memory"
    # Kit can terminate before result.json records a Python exception.
    with log.open(errors="replace") as stream:
        if any(OOM.match(line.strip()) for line in stream):
            return "out_of_memory"
    if result.get("termination_reason") == "runtime_error":
        return "runtime_error"
    if timed_out:
        return "timeout"
    if code in (-signal.SIGSEGV, -signal.SIGBUS, -signal.SIGABRT, -signal.SIGKILL):
        return "crash"
    if code < 0:
        return "signal"
    if completed:
        return "wrong_task" if code == 0 else "process_error"
    return "incomplete"


def result_scores(result, suite):
    """Read a finished child's result at the file boundary before it enters suite totals."""
    event = result["termination_reason"]
    if not isinstance(event, str) or not event.strip():
        raise ValueError("termination_reason must name the ending event")
    if type(result["valid_metric_sample"]) is not bool:
        raise ValueError("valid_metric_sample must be boolean")
    if not result["valid_metric_sample"]:
        return None

    scores = dict.fromkeys(METRICS)
    for name in ("sr", "spl", *SUITE_METRICS[suite]):
        field = METRICS[name]
        value = result[field]
        if name == "sr" or (name == "collision_free_success" and value is not None):
            if type(value) is not bool:
                raise ValueError(f"{field} must be boolean")
        elif value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
            raise ValueError(f"{field} must be a number in [0, 1] or null")
        scores[name] = value
    return scores


def summarize(rows):
    finished = [r for r in rows if r["status"] == "completed"]
    scored = [r["scores"] for r in finished if r["scores"] is not None]
    metrics = {}
    for name in METRICS:
        values = [scores[name] for scores in scored if scores[name] is not None]
        metrics[name] = dict(mean=sum(values) / len(values) if values else None, count=len(values))
    return dict(planned=len(rows), started=sum(bool(r["attempts"]) for r in rows),
                completed=len(finished), valid_metric_samples=len(scored),
                failed_runs=sum(r["status"] == "failed" for r in rows),
                failed_navigation=sum(scores["sr"] is False for scores in scored),
                recovered=sum(len(r["attempts"]) > 1 for r in finished), metrics=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task-root", type=Path, default=ROOT / "task/navigation")
    parser.add_argument("--suites", nargs="+", choices=SUITES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New batch directory")
    parser.add_argument("--attempt-timeout", type=float, metavar="SECONDS",
                        help="Wall-clock limit per child, including startup and shutdown "
                             f"(default: episode wall budget plus {ATTEMPT_OVERHEAD_SECONDS} seconds)")
    parser.add_argument("episode_args", nargs=argparse.REMAINDER, help="Single-episode options after --")
    args = parser.parse_args(argv)
    root = args.task_root.resolve()
    suites = list(dict.fromkeys(args.suites))
    rows = []
    for suite in suites:
        tasks = sorted((root / suite).glob("*/task.json"))
        if not tasks:
            parser.error(f"No tasks in {root / suite}")
        rows.extend(dict(task=str(task.relative_to(root)), suite=suite, status="pending", attempts=[])
                    for task in tasks)

    if args.episode_args[:1] != ["--"]:
        parser.error("Pass single-episode options after --")
    forward = args.episode_args[1:]
    first = root / rows[0]["task"]
    episode = parse_episode_args(["--task", str(first), "--output", str(args.output), *forward])
    if episode.task != first or episode.output != args.output:
        parser.error("The batch owns --task and --output and starts each attempt from its source task")

    timeout = args.attempt_timeout
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        parser.error("--attempt-timeout must be finite and positive")

    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(task_root=str(root), seed=episode.seed, repeat_index=0,
                  attempt_timeout_seconds=timeout, episodes=rows)

    def save():
        report["suites"] = {s: summarize([r for r in rows if r["suite"] == s]) for s in suites}
        write_json(args.output / "summary.json", report)

    for row in rows:
        task = root / row["task"]
        directory = args.output / Path(row["task"]).parent
        directory.mkdir(parents=True)
        for number in (1, 2):
            run = directory / f"attempt-{number}"
            log = run.with_suffix(".log")
            attempt = dict(directory=str(run.relative_to(args.output)), log=str(log.relative_to(args.output)))
            row["attempts"].append(attempt)
            row["status"] = "running"
            save()
            command = [sys.executable, str(EPISODE), *forward, "--task", str(task), "--output", str(run)]
            code, timed_out = run_attempt(command, log, timeout, run / "result.json")
            result = read_episode_record(run / "result.json") or {}
            attempt["timeout_seconds"] = timeout if timeout is not None else ATTEMPT_OVERHEAD_SECONDS + episode_wall_seconds(result)
            attempt["exit_code"] = code
            reason = failure_reason(code, result, log, task_id=task.parent.name, timed_out=timed_out)
            error = result.get("error")
            if reason is None:
                try:
                    row["scores"] = result_scores(result, row["suite"])
                except (KeyError, ValueError) as exc:
                    reason = "incomplete"
                    error = f"{run / 'result.json'}: {exc}"
                else:
                    row["status"] = "completed"
                    break
            attempt.update(reason=reason, error=error)
            if code < 0:
                attempt["signal"] = -code
            row["status"] = "failed"
            if reason not in ("crash", "incomplete", "timeout"):
                break
        save()
    return int(any(r["status"] == "failed" for r in rows))


if __name__ == "__main__":
    # Run the active child's cleanup when a job scheduler terminates the batch.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    sys.exit(main())
