"""
Vectorized Environment Implementations

Supports running multiple environments in parallel for efficient data collection.
"""

import gymnasium as gym
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Callable, Any
from multiprocessing import Process, Pipe


class VecEnv(ABC):
    """
    Abstract base class for vectorized environments.

    A vectorized environment runs multiple independent copies of an environment
    in parallel, which significantly speeds up data collection for on-policy
    algorithms like PPO.
    """

    def __init__(self, n_envs: int, observation_space: gym.Space, action_space: gym.Space):
        self.n_envs = n_envs
        self.observation_space = observation_space
        self.action_space = action_space
        self._current_obs = None

    @abstractmethod
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """
        Take a step in all environments.

        Args:
            actions: Actions for each environment, shape (n_envs,) or (n_envs, action_dim)

        Returns:
            observations: (n_envs, obs_dim)
            rewards: (n_envs,)
            terminated: (n_envs,)
            truncated: (n_envs,)
            infos: List of info dicts
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List[dict]]:
        """Reset all environments."""
        raise NotImplementedError

    @abstractmethod
    def close(self):
        """Clean up resources."""
        raise NotImplementedError

    def get_current_obs(self) -> np.ndarray:
        """Get current observations."""
        return self._current_obs


class DummyVecEnv(VecEnv):
    """
    Synchronous vectorized environment.

    Runs environments sequentially in the same process. Simpler but slower
    than SubprocVecEnv for CPU-bound environments.
    """

    def __init__(self, env_fns: List[Callable[[], gym.Env]]):
        """
        Args:
            env_fns: List of functions that create environments
        """
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]

        super().__init__(
            n_envs=len(env_fns),
            observation_space=env.observation_space,
            action_space=env.action_space,
        )

        # Pre-allocate buffers
        obs_shape = env.observation_space.shape
        self._obs_buffer = np.zeros((self.n_envs,) + obs_shape, dtype=np.float32)
        self._reward_buffer = np.zeros(self.n_envs, dtype=np.float32)
        self._terminated_buffer = np.zeros(self.n_envs, dtype=bool)
        self._truncated_buffer = np.zeros(self.n_envs, dtype=bool)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        infos = []

        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(action)

            # Auto-reset on episode end
            if terminated or truncated:
                # Store final info before reset
                info["terminal_observation"] = obs
                info["episode"] = {
                    "r": info.get("episode", {}).get("r", reward),
                    "l": info.get("episode", {}).get("l", 1),
                }
                obs, _ = env.reset()

            self._obs_buffer[i] = obs
            self._reward_buffer[i] = reward
            self._terminated_buffer[i] = terminated
            self._truncated_buffer[i] = truncated
            infos.append(info)

        self._current_obs = self._obs_buffer.copy()
        return (
            self._obs_buffer.copy(),
            self._reward_buffer.copy(),
            self._terminated_buffer.copy(),
            self._truncated_buffer.copy(),
            infos,
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List[dict]]:
        infos = []
        for i, env in enumerate(self.envs):
            env_seed = seed + i if seed is not None else None
            obs, info = env.reset(seed=env_seed)
            self._obs_buffer[i] = obs
            infos.append(info)

        self._current_obs = self._obs_buffer.copy()
        return self._obs_buffer.copy(), infos

    def close(self):
        for env in self.envs:
            env.close()


def _worker(remote, parent_remote, env_fn):
    """Worker process for SubprocVecEnv."""
    parent_remote.close()
    env = env_fn()

    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                if terminated or truncated:
                    info["terminal_observation"] = obs
                    obs, _ = env.reset()
                remote.send((obs, reward, terminated, truncated, info))
            elif cmd == "reset":
                obs, info = env.reset(seed=data)
                remote.send((obs, info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            else:
                raise NotImplementedError(f"Unknown command: {cmd}")
        except EOFError:
            break


class SubprocVecEnv(VecEnv):
    """
    Asynchronous vectorized environment using multiprocessing.

    Each environment runs in its own process, allowing true parallelism.
    More efficient for CPU-bound environments but has communication overhead.
    """

    def __init__(self, env_fns: List[Callable[[], gym.Env]]):
        """
        Args:
            env_fns: List of functions that create environments
        """
        n_envs = len(env_fns)
        self.waiting = False
        self.closed = False

        # Create pipes for communication
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(n_envs)])

        # Start worker processes
        self.processes = []
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
            process = Process(target=_worker, args=(work_remote, remote, env_fn))
            process.daemon = True
            process.start()
            self.processes.append(process)
            work_remote.close()

        # Get spaces from first environment
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()

        super().__init__(n_envs, observation_space, action_space)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        # Send actions to all workers
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))

        # Collect results
        results = [remote.recv() for remote in self.remotes]
        obs, rewards, terminated, truncated, infos = zip(*results)

        self._current_obs = np.stack(obs)
        return (
            np.stack(obs),
            np.array(rewards, dtype=np.float32),
            np.array(terminated, dtype=bool),
            np.array(truncated, dtype=bool),
            list(infos),
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List[dict]]:
        for i, remote in enumerate(self.remotes):
            env_seed = seed + i if seed is not None else None
            remote.send(("reset", env_seed))

        results = [remote.recv() for remote in self.remotes]
        obs, infos = zip(*results)

        self._current_obs = np.stack(obs)
        return np.stack(obs), list(infos)

    def close(self):
        if self.closed:
            return

        for remote in self.remotes:
            remote.send(("close", None))

        for process in self.processes:
            process.join()

        self.closed = True


def make_vec_env(
    env_id: str,
    n_envs: int = 1,
    seed: Optional[int] = None,
    vec_env_cls: type = DummyVecEnv,
    wrapper_kwargs: Optional[dict] = None,
) -> VecEnv:
    """
    Create a vectorized environment.

    Args:
        env_id: Gymnasium environment ID
        n_envs: Number of parallel environments
        seed: Random seed
        vec_env_cls: Vectorized environment class (DummyVecEnv or SubprocVecEnv)
        wrapper_kwargs: Additional kwargs for environment wrappers

    Returns:
        Vectorized environment
    """
    wrapper_kwargs = wrapper_kwargs or {}

    def make_env(env_seed):
        def _init():
            env = gym.make(env_id)
            env.reset(seed=env_seed)
            return env
        return _init

    env_fns = [make_env(seed + i if seed else None) for i in range(n_envs)]
    return vec_env_cls(env_fns)


class RecordEpisodeStatistics(gym.Wrapper):
    """
    Wrapper that records episode statistics (return and length).
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.episode_return = 0.0
        self.episode_length = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += reward
        self.episode_length += 1

        if terminated or truncated:
            info["episode"] = {
                "r": self.episode_return,
                "l": self.episode_length,
            }
            self.episode_return = 0.0
            self.episode_length = 0

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.episode_return = 0.0
        self.episode_length = 0
        return self.env.reset(**kwargs)
