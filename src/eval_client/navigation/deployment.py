"""Benchmark observation, recording and deadline hooks for policy deploy entrypoints.

The selected LivinPolicyLab deploy module owns the inference loop and model reset.
These interfaces only adapt existing benchmark resources; they load no model.
"""

from importlib import import_module
import re
import time

def policy_deploy(server_info):
    name = server_info.get("policy_name")
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None:
        raise ValueError("Policy server must declare policy_name; restart it with the current LivinPolicyLab service")
    module = import_module(f"LivinPolicyLab.policy.{name}.deploy")
    if not callable(getattr(module, "eval_one_episode", None)):
        raise ValueError(f"{name}/deploy.py must provide eval_one_episode")
    return module


class _EpisodeEnded(Exception):
    """Unwind deploy when its next RPC would exceed the benchmark budget."""


class EpisodeModelClient:
    """Forward existing client calls with benchmark deadline and timing hooks."""

    def __init__(self, client, episode):
        self.client = client
        self.episode = episode

    def __getattr__(self, name):
        return getattr(self.client, name)

    def call(self, func_name=None, obs=None, **kwargs):
        from client_server.ws.protocol.exceptions import ErrorCode, WsError

        executor = self.episode.env.trajectory_executor
        self.episode.check_observation_time()
        if self.episode.is_episode_end():
            raise _EpisodeEnded
        remaining = executor.wall_budget - (time.monotonic() - executor.started)
        if remaining <= 0:
            self.episode.is_episode_end()
            raise _EpisodeEnded
        config = self.client._client.config
        previous_timeout = config.request_timeout_s
        overall_deadline_first = remaining < previous_timeout
        config.request_timeout_s = min(previous_timeout, remaining)
        started = time.monotonic()
        try:
            return self.client.call(func_name=func_name, obs=obs, **kwargs)
        except WsError as exc:
            if (exc.code == ErrorCode.TIMEOUT and overall_deadline_first
                    and time.monotonic() - executor.started >= executor.wall_budget):
                self.episode.is_episode_end()
                raise _EpisodeEnded from exc
            raise
        finally:
            config.request_timeout_s = previous_timeout
            self.episode.wall_breakdown["model_rpc_seconds"] += time.monotonic() - started
            self.episode.check_observation_time()


def run_policy_episode(deploy, episode, client):
    bounded_client = EpisodeModelClient(client, episode)
    try:
        deploy.eval_one_episode(episode, bounded_client)
    except _EpisodeEnded:
        pass
    if not episode.is_episode_end():
        raise RuntimeError("Policy deploy returned before the environment terminated the episode")
