"""
Rollout Buffer for PPO

Stores trajectories collected during rollouts and computes Generalized Advantage
Estimation (GAE) for policy gradient updates.
"""

import numpy as np
import torch
from typing import Generator, Optional, NamedTuple


class RolloutBufferSamples(NamedTuple):
    """Named tuple for batch samples from the buffer."""
    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_values: torch.Tensor


class RolloutBuffer:
    """
    Rollout buffer for on-policy algorithms like PPO.

    Stores transitions (s, a, r, done, log_prob, value) and computes GAE
    advantages after each rollout.

    The buffer is designed for vectorized environments, storing data in shape
    (n_steps, n_envs, ...) and flattening for minibatch sampling.
    """

    def __init__(
        self,
        buffer_size: int,
        n_envs: int,
        obs_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
        continuous: bool = False,
    ):
        """
        Args:
            buffer_size: Number of steps to store per environment
            n_envs: Number of parallel environments
            obs_dim: Observation dimension
            action_dim: Action dimension
            gamma: Discount factor for returns
            gae_lambda: Lambda for GAE computation
            device: Device to store tensors on
            continuous: Whether actions are continuous
        """
        self.buffer_size = buffer_size
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.continuous = continuous

        self.pos = 0
        self.full = False

        # Pre-allocate buffers
        self.observations = np.zeros((buffer_size, n_envs, obs_dim), dtype=np.float32)
        if continuous:
            self.actions = np.zeros((buffer_size, n_envs, action_dim), dtype=np.float32)
        else:
            self.actions = np.zeros((buffer_size, n_envs), dtype=np.int64)
        self.rewards = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.dones = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.values = np.zeros((buffer_size, n_envs), dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.returns = np.zeros((buffer_size, n_envs), dtype=np.float32)

    def reset(self):
        """Reset the buffer for a new rollout."""
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        log_prob: np.ndarray,
        value: np.ndarray,
    ):
        """
        Add a transition to the buffer.

        Args:
            obs: Observations (n_envs, obs_dim)
            action: Actions (n_envs,) or (n_envs, action_dim)
            reward: Rewards (n_envs,)
            done: Done flags (n_envs,)
            log_prob: Log probabilities (n_envs,)
            value: Value estimates (n_envs,)
        """
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.log_probs[self.pos] = log_prob
        self.values[self.pos] = value

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def compute_returns_and_advantages(self, last_values: np.ndarray, last_dones: np.ndarray):
        """
        Compute GAE advantages and returns after rollout completion.

        Uses Generalized Advantage Estimation (GAE) from Schulman et al., 2016:
        A_t = delta_t + (gamma * lambda) * delta_{t+1} + ... + (gamma * lambda)^{T-t+1} * delta_{T-1}
        where delta_t = r_t + gamma * V(s_{t+1}) * (1 - done) - V(s_t)

        Args:
            last_values: Value estimates for the last state (n_envs,)
            last_dones: Done flags for the last state (n_envs,)
        """
        last_gae_lam = 0

        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - last_dones
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_values = self.values[step + 1]

            # TD error: delta = r + gamma * V(s') * (1-done) - V(s)
            delta = (
                self.rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self.values[step]
            )

            # GAE: A_t = delta_t + gamma * lambda * (1-done) * A_{t+1}
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam

        # Returns = Advantages + Values
        self.returns = self.advantages + self.values

    def get(self, batch_size: Optional[int] = None) -> Generator[RolloutBufferSamples, None, None]:
        """
        Generate minibatches for training.

        Args:
            batch_size: Size of minibatches. If None, return all data.

        Yields:
            RolloutBufferSamples: Named tuple with batch data
        """
        total_size = self.buffer_size * self.n_envs
        indices = np.random.permutation(total_size)

        # Flatten arrays: (n_steps, n_envs, ...) -> (n_steps * n_envs, ...)
        observations = self.observations.reshape(-1, self.obs_dim)
        if self.continuous:
            actions = self.actions.reshape(-1, self.action_dim)
        else:
            actions = self.actions.reshape(-1)
        log_probs = self.log_probs.reshape(-1)
        advantages = self.advantages.reshape(-1)
        returns = self.returns.reshape(-1)
        values = self.values.reshape(-1)

        if batch_size is None:
            batch_size = total_size

        start_idx = 0
        while start_idx < total_size:
            batch_indices = indices[start_idx : start_idx + batch_size]

            yield RolloutBufferSamples(
                observations=torch.tensor(observations[batch_indices], device=self.device),
                actions=torch.tensor(actions[batch_indices], device=self.device),
                old_log_probs=torch.tensor(log_probs[batch_indices], device=self.device),
                advantages=torch.tensor(advantages[batch_indices], device=self.device),
                returns=torch.tensor(returns[batch_indices], device=self.device),
                old_values=torch.tensor(values[batch_indices], device=self.device),
            )

            start_idx += batch_size

    @property
    def size(self) -> int:
        """Return the total number of transitions stored."""
        return self.buffer_size * self.n_envs if self.full else self.pos * self.n_envs
