"""
PPO Agent Implementation

Main PPO algorithm implementation with clipped surrogate objective.
Based on "Proximal Policy Optimization Algorithms" (Schulman et al., 2017)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from typing import Dict, Optional, Tuple, Any
from pathlib import Path

from .network import ActorCritic
from .buffer import RolloutBuffer


class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent.

    Implements PPO-Clip algorithm with the following features:
    - Clipped surrogate objective for stable policy updates
    - Value function clipping (optional)
    - Generalized Advantage Estimation (GAE)
    - Entropy bonus for exploration
    - Linear learning rate annealing
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: list = [64, 64],
        activation: str = "tanh",
        continuous: bool = False,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        clip_value: bool = True,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
        n_steps: int = 2048,
        n_envs: int = 1,
        device: str = "auto",
        ortho_init: bool = True,
    ):
        """
        Initialize PPO Agent.

        Args:
            obs_dim: Observation space dimension
            action_dim: Action space dimension
            hidden_sizes: Hidden layer sizes for actor-critic network
            activation: Activation function ("tanh" or "relu")
            continuous: Whether action space is continuous
            lr: Learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_ratio: PPO clip parameter (epsilon)
            clip_value: Whether to clip value function updates
            value_coef: Value loss coefficient (c1)
            entropy_coef: Entropy bonus coefficient (c2)
            max_grad_norm: Maximum gradient norm for clipping
            n_epochs: Number of epochs per update
            batch_size: Minibatch size
            n_steps: Number of steps per rollout
            n_envs: Number of parallel environments
            device: Device to use ("cpu", "cuda", or "auto")
            ortho_init: Use orthogonal initialization
        """
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.continuous = continuous

        # Hyperparameters
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.clip_value = clip_value
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.n_steps = n_steps
        self.n_envs = n_envs

        # Initialize actor-critic network
        self.policy = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            continuous=continuous,
            ortho_init=ortho_init,
        ).to(self.device)

        # Optimizer
        self.optimizer = Adam(self.policy.parameters(), lr=lr, eps=1e-5)

        # Initialize rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=n_steps,
            n_envs=n_envs,
            obs_dim=obs_dim,
            action_dim=action_dim,
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=self.device,
            continuous=continuous,
        )

        # Training statistics
        self.total_timesteps = 0
        self._current_lr = lr

    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict action for given observation.

        Args:
            obs: Observation array
            deterministic: Whether to use deterministic policy

        Returns:
            action: Action to take
            log_prob: Log probability of the action
            value: Value estimate
        """
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
            action, log_prob, _, value = self.policy.get_action_and_value(
                obs_tensor, deterministic=deterministic
            )

        return (
            action.cpu().numpy(),
            log_prob.cpu().numpy(),
            value.cpu().numpy(),
        )

    def update(self) -> Dict[str, float]:
        """
        Perform PPO update using collected rollout data.

        Returns:
            Dictionary of training statistics
        """
        # Storage for statistics
        pg_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []
        approx_kl_divs = []

        # Train for n_epochs
        for epoch in range(self.n_epochs):
            for batch in self.buffer.get(self.batch_size):
                # Get current policy outputs
                log_prob, entropy, values = self.policy.evaluate_actions(
                    batch.observations, batch.actions
                )

                # Normalize advantages (crucial for stability)
                advantages = batch.advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Policy ratio: r(theta) = pi_theta(a|s) / pi_theta_old(a|s)
                ratio = torch.exp(log_prob - batch.old_log_probs)

                # Clipped surrogate objective
                # L^CLIP = min(r * A, clip(r, 1-eps, 1+eps) * A)
                pg_loss1 = advantages * ratio
                pg_loss2 = advantages * torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
                pg_loss = -torch.min(pg_loss1, pg_loss2).mean()

                # Value loss with optional clipping
                if self.clip_value:
                    # Clipped value loss
                    values_clipped = batch.old_values + torch.clamp(
                        values - batch.old_values, -self.clip_ratio, self.clip_ratio
                    )
                    value_loss1 = (values - batch.returns) ** 2
                    value_loss2 = (values_clipped - batch.returns) ** 2
                    value_loss = 0.5 * torch.max(value_loss1, value_loss2).mean()
                else:
                    value_loss = 0.5 * ((values - batch.returns) ** 2).mean()

                # Entropy loss (negative because we want to maximize entropy)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    pg_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Collect statistics
                with torch.no_grad():
                    clip_fraction = ((ratio - 1).abs() > self.clip_ratio).float().mean().item()
                    approx_kl = ((ratio - 1) - (ratio.log())).mean().item()

                pg_losses.append(pg_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(-entropy_loss.item())
                clip_fractions.append(clip_fraction)
                approx_kl_divs.append(approx_kl)

        # Compute mean statistics
        stats = {
            "loss/policy": np.mean(pg_losses),
            "loss/value": np.mean(value_losses),
            "loss/entropy": np.mean(entropy_losses),
            "policy/clip_fraction": np.mean(clip_fractions),
            "policy/approx_kl": np.mean(approx_kl_divs),
            "policy/learning_rate": self._current_lr,
        }

        return stats

    def collect_rollout(self, env, callback=None) -> int:
        """
        Collect rollout data using current policy.

        Args:
            env: Vectorized environment
            callback: Optional callback function called after each step

        Returns:
            Number of timesteps collected
        """
        self.buffer.reset()
        obs = env.get_current_obs()

        for step in range(self.n_steps):
            # Get action from policy
            action, log_prob, value = self.predict(obs)

            # Take step in environment
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = np.logical_or(terminated, truncated)

            # Store transition
            self.buffer.add(obs, action, reward, done, log_prob, value)

            obs = next_obs
            self.total_timesteps += self.n_envs

            if callback is not None:
                callback(locals(), globals())

        # Compute returns and advantages
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
            last_values = self.policy.get_value(obs_tensor).cpu().numpy().squeeze(-1)

        # Get done flags for last step
        last_dones = done.astype(np.float32)
        self.buffer.compute_returns_and_advantages(last_values, last_dones)

        return self.n_steps * self.n_envs

    def set_learning_rate(self, lr: float):
        """Update learning rate."""
        self._current_lr = lr
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def save(self, path: str):
        """Save model checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "total_timesteps": self.total_timesteps,
            "hyperparameters": {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "continuous": self.continuous,
                "lr": self.lr,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_ratio": self.clip_ratio,
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
            }
        }, path)

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.total_timesteps = checkpoint["total_timesteps"]

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto") -> "PPOAgent":
        """Create agent from checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        hp = checkpoint["hyperparameters"]

        agent = cls(
            obs_dim=hp["obs_dim"],
            action_dim=hp["action_dim"],
            continuous=hp["continuous"],
            lr=hp["lr"],
            gamma=hp["gamma"],
            gae_lambda=hp["gae_lambda"],
            clip_ratio=hp["clip_ratio"],
            value_coef=hp["value_coef"],
            entropy_coef=hp["entropy_coef"],
            device=device,
        )

        agent.load(path)
        return agent
