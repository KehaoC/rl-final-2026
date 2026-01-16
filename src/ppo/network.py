"""
Actor-Critic Network for PPO

Implements the policy (actor) and value (critic) networks with shared or separate
feature extractors. Supports both discrete and continuous action spaces.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal
from typing import Tuple, List, Optional


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0):
    """
    Orthogonal initialization for linear layers.
    This is crucial for PPO's training stability.

    Args:
        layer: Linear layer to initialize
        std: Standard deviation for orthogonal init (sqrt(2) for hidden, 0.01 for output)
        bias_const: Constant to initialize bias
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """
    Actor-Critic network with separate actor and critic heads.

    The network architecture follows the original PPO paper:
    - Two hidden layers with 64 units each (configurable)
    - Tanh activation (can be changed to ReLU)
    - Orthogonal initialization
    - Separate actor and critic heads

    For discrete actions: outputs logits for categorical distribution
    For continuous actions: outputs mean and log_std for normal distribution
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [64, 64],
        activation: str = "tanh",
        continuous: bool = False,
        ortho_init: bool = True,
    ):
        """
        Args:
            obs_dim: Dimension of observation space
            action_dim: Dimension of action space (num actions for discrete)
            hidden_sizes: List of hidden layer sizes
            activation: Activation function ("tanh" or "relu")
            continuous: Whether action space is continuous
            ortho_init: Use orthogonal initialization
        """
        super().__init__()

        self.continuous = continuous
        self.action_dim = action_dim

        # Select activation function
        if activation == "tanh":
            act_fn = nn.Tanh
        elif activation == "relu":
            act_fn = nn.ReLU
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build actor network
        actor_layers = []
        prev_dim = obs_dim
        for hidden_size in hidden_sizes:
            actor_layers.append(nn.Linear(prev_dim, hidden_size))
            actor_layers.append(act_fn())
            prev_dim = hidden_size
        self.actor_backbone = nn.Sequential(*actor_layers)

        # Build critic network (separate backbone)
        critic_layers = []
        prev_dim = obs_dim
        for hidden_size in hidden_sizes:
            critic_layers.append(nn.Linear(prev_dim, hidden_size))
            critic_layers.append(act_fn())
            prev_dim = hidden_size
        self.critic_backbone = nn.Sequential(*critic_layers)

        # Output heads
        if continuous:
            # For continuous actions: output mean, learn log_std as parameter
            self.actor_head = nn.Linear(hidden_sizes[-1], action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            # For discrete actions: output logits
            self.actor_head = nn.Linear(hidden_sizes[-1], action_dim)

        self.critic_head = nn.Linear(hidden_sizes[-1], 1)

        # Apply orthogonal initialization
        if ortho_init:
            self._init_weights()

    def _init_weights(self):
        """Apply orthogonal initialization to all layers."""
        for module in self.actor_backbone.modules():
            if isinstance(module, nn.Linear):
                layer_init(module)

        for module in self.critic_backbone.modules():
            if isinstance(module, nn.Linear):
                layer_init(module)

        # Actor head with smaller std for exploration
        layer_init(self.actor_head, std=0.01)
        # Critic head with std=1
        layer_init(self.critic_head, std=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both actor and critic.

        Args:
            obs: Observation tensor of shape (batch, obs_dim)

        Returns:
            action_logits_or_mean: For discrete, logits; for continuous, action mean
            value: State value estimate
        """
        actor_features = self.actor_backbone(obs)
        critic_features = self.critic_backbone(obs)

        action_output = self.actor_head(actor_features)
        value = self.critic_head(critic_features)

        return action_output, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get value estimate only (useful for GAE computation)."""
        critic_features = self.critic_backbone(obs)
        return self.critic_head(critic_features)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action, log probability, entropy, and value.

        This is the main method used during both rollout collection and training.

        Args:
            obs: Observation tensor
            action: Optional action to evaluate (for training)
            deterministic: If True, return deterministic action (for evaluation)

        Returns:
            action: Sampled or provided action
            log_prob: Log probability of the action
            entropy: Entropy of the action distribution
            value: State value estimate
        """
        action_output, value = self.forward(obs)

        if self.continuous:
            # Continuous action space
            mean = action_output
            std = torch.exp(self.log_std)
            dist = Normal(mean, std)

            if action is None:
                if deterministic:
                    action = mean
                else:
                    action = dist.sample()

            # Sum log_prob across action dimensions
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
        else:
            # Discrete action space
            logits = action_output
            dist = Categorical(logits=logits)

            if action is None:
                if deterministic:
                    action = torch.argmax(logits, dim=-1)
                else:
                    action = dist.sample()

            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.

        Args:
            obs: Batch of observations
            actions: Batch of actions to evaluate

        Returns:
            log_prob: Log probabilities of the actions
            entropy: Entropy of the distributions
            values: Value estimates
        """
        _, log_prob, entropy, value = self.get_action_and_value(obs, actions)
        return log_prob, entropy, value


class CNNActorCritic(nn.Module):
    """
    CNN-based Actor-Critic for image observations (e.g., Atari).
    Uses the Nature DQN architecture for feature extraction.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int],
        action_dim: int,
        continuous: bool = False,
    ):
        super().__init__()

        self.continuous = continuous
        self.action_dim = action_dim

        # Nature DQN CNN architecture
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(obs_shape[0], 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Calculate CNN output size
        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            cnn_out_dim = self.cnn(dummy).shape[1]

        # Actor head
        self.actor = nn.Sequential(
            layer_init(nn.Linear(cnn_out_dim, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, action_dim), std=0.01),
        )

        # Critic head
        self.critic = nn.Sequential(
            layer_init(nn.Linear(cnn_out_dim, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 1), std=1.0),
        )

        if continuous:
            self.log_std = nn.Parameter(torch.zeros(action_dim))

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same interface as ActorCritic."""
        features = self.cnn(obs / 255.0)  # Normalize pixel values

        action_output = self.actor(features)
        value = self.critic(features)

        if self.continuous:
            mean = action_output
            std = torch.exp(self.log_std)
            dist = Normal(mean, std)

            if action is None:
                action = mean if deterministic else dist.sample()

            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
        else:
            dist = Categorical(logits=action_output)

            if action is None:
                action = torch.argmax(action_output, dim=-1) if deterministic else dist.sample()

            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.cnn(obs / 255.0)
        return self.critic(features)
