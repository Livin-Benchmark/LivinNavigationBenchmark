import gymnasium as gym

gym.register(
    id="LivinNavigation-v0",
    entry_point="env.environment.isaac.navigation_env:LivinNavigationEnv",
    disable_env_checker=True,
    order_enforce=False,
    kwargs={"env_cfg_entry_point": "env.environment.isaac.navigation_env:LivinNavigationEnvCfg"},
)
