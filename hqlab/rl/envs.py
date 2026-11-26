import gymnasium as gym


def make_env(name: str, seed: int) -> gym.Env:
    """Make a Gymnasium environment with a seeded action space."""
    env = gym.make(name)
    env.action_space.seed(seed)
    return env
