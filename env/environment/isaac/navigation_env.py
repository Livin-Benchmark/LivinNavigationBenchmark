from collections.abc import Sequence

from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass


@configclass
class LivinNavigationEnvCfg(DirectRLEnvCfg):
    decimation: int = 3
    episode_length_s: float = 2000 * (1 / 60) * decimation
    observation_space: int = 0
    action_space: int = 0
    state_space: int = 0

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=4.0,
    )
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(),
    )


class LivinNavigationEnv(DirectRLEnv):
    cfg: LivinNavigationEnvCfg
    env_spacing: float = 4.0

    def __init__(self, cfg: LivinNavigationEnvCfg, render_mode: str | None = None, *, callbacks, **kwargs):
        self.callbacks = callbacks
        super().__init__(cfg, render_mode, **kwargs)

    def _setup_scene(self):
        self.callbacks["_setup_scene"](self)
        self.scene.clone_environments(copy_from_source=True)
        self.callbacks["_post_setup_scene"](self)

    def _get_observations(self):
        pass

    def _get_dones(self):
        pass

    def _get_states(self):
        pass

    def _get_rewards(self):
        pass

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        self.callbacks["_reset_idx"](self, env_ids)

    def _apply_action(self):
        pass

    def _pre_physics_step(self, actions, env_ids):
        pass

    def sim_step(self, render: bool = True):
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.scene.write_data_to_sim()
            monitor = getattr(self, "contact_monitor", None)
            if monitor is not None:
                monitor.before_physics_step()
            self.sim.step(render=False)
            if monitor is not None:
                monitor.after_physics_step(time=self.sim.current_time, physics_step=self._sim_step_counter)
            if (
                self.cfg.sim.render_interval > 0
                and self._sim_step_counter % self.cfg.sim.render_interval == 0
                and is_rendering
                and render
            ):
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        return self.extras
