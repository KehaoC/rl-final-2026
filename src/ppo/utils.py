"""
Utility functions for PPO implementation.

Includes:
- Seed setting for reproducibility
- Learning rate schedulers
- Logging utilities
"""

import random
import numpy as np
import torch
from typing import Callable, Optional


def set_seed(seed: int, deterministic: bool = True):
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed value
        deterministic: If True, use deterministic CUDA operations (slower but reproducible)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    Args:
        initial_value: Initial learning rate

    Returns:
        Function that takes progress (0 to 1) and returns current learning rate
    """
    def schedule(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return schedule


def constant_schedule(value: float) -> Callable[[float], float]:
    """Constant schedule that returns the same value."""
    def schedule(progress_remaining: float) -> float:
        return value
    return schedule


def get_schedule(schedule_type: str, initial_value: float) -> Callable[[float], float]:
    """
    Get learning rate schedule function.

    Args:
        schedule_type: Type of schedule ("linear" or "constant")
        initial_value: Initial learning rate

    Returns:
        Schedule function
    """
    if schedule_type == "linear":
        return linear_schedule(initial_value)
    elif schedule_type == "constant":
        return constant_schedule(initial_value)
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")


class RunningMeanStd:
    """
    Running mean and standard deviation calculator.

    Used for observation and reward normalization.
    """

    def __init__(self, epsilon: float = 1e-4, shape: tuple = ()):
        """
        Args:
            epsilon: Small constant for numerical stability
            shape: Shape of the values to track
        """
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        """Update running statistics with new batch of values."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        """Update from pre-computed moments."""
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = M2 / total_count

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)


class AverageMeter:
    """Track running average of a metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Logger:
    """Simple logger for training statistics."""

    def __init__(self, log_dir: Optional[str] = None, use_tensorboard: bool = True):
        """
        Args:
            log_dir: Directory for logs
            use_tensorboard: Whether to use TensorBoard
        """
        self.log_dir = log_dir
        self.use_tensorboard = use_tensorboard
        self.writer = None

        if use_tensorboard and log_dir:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)

        self.episode_rewards = []
        self.episode_lengths = []

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value."""
        if self.writer:
            self.writer.add_scalar(tag, value, step)

    def log_episode(self, reward: float, length: int):
        """Log episode statistics."""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)

    def get_episode_stats(self, n_episodes: int = 100):
        """Get statistics for last n episodes."""
        rewards = self.episode_rewards[-n_episodes:]
        lengths = self.episode_lengths[-n_episodes:]

        return {
            "mean_reward": np.mean(rewards) if rewards else 0,
            "std_reward": np.std(rewards) if rewards else 0,
            "mean_length": np.mean(lengths) if lengths else 0,
            "n_episodes": len(rewards),
        }

    def close(self):
        """Close logger."""
        if self.writer:
            self.writer.close()


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Compute explained variance.

    explained_var = 1 - Var[y_true - y_pred] / Var[y_true]

    Returns:
        Explained variance (1 is perfect prediction, 0 is baseline)
    """
    var_y = np.var(y_true)
    if var_y == 0:
        return np.nan
    return 1 - np.var(y_true - y_pred) / var_y
