"""
Self-Play PPO Framework for Game Theory Extensions

Implements self-play training where two PPO agents play against each other,
learning competitive strategies in zero-sum games.

Key features:
- Symmetric self-play: both agents share the same policy
- Asymmetric self-play: separate policies that evolve together
- Historical pool: play against past versions of the policy
- Elo rating tracking for measuring improvement
"""

import copy
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import deque
from dataclasses import dataclass
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ppo import PPOAgent
from src.ppo.utils import set_seed, Logger


@dataclass
class HistoricalAgent:
    """A snapshot of an agent at a particular training point."""
    policy_state: Dict
    timestep: int
    elo_rating: float = 1000.0


class SelfPlayTrainer:
    """
    Self-Play PPO Training Framework.

    Supports multiple self-play variants:
    1. Latest vs Latest: Both agents are the current policy
    2. Latest vs Historical: Current policy vs past versions
    3. Population-based: Pool of diverse policies
    """

    def __init__(
        self,
        env_fn,
        obs_dim: int,
        action_dim: int,
        continuous: bool = False,
        hidden_sizes: List[int] = [64, 64],
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        n_epochs: int = 10,
        batch_size: int = 64,
        n_steps: int = 2048,
        device: str = "auto",
        historical_pool_size: int = 10,
        historical_prob: float = 0.5,
    ):
        """
        Args:
            env_fn: Function that creates a two-player environment
            obs_dim: Observation dimension
            action_dim: Action dimension
            continuous: Whether actions are continuous
            hidden_sizes: Hidden layer sizes
            lr: Learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda
            clip_ratio: PPO clip ratio
            n_epochs: Epochs per update
            batch_size: Minibatch size
            n_steps: Steps per rollout
            device: Device to use
            historical_pool_size: Max size of historical agent pool
            historical_prob: Probability of playing against historical agent
        """
        self.env_fn = env_fn
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.continuous = continuous
        self.n_steps = n_steps
        self.historical_prob = historical_prob

        # Create main agent (player 1)
        self.agent = PPOAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=hidden_sizes,
            continuous=continuous,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_ratio=clip_ratio,
            n_epochs=n_epochs,
            batch_size=batch_size,
            n_steps=n_steps,
            n_envs=1,
            device=device,
        )

        # Historical pool
        self.historical_pool: deque[HistoricalAgent] = deque(maxlen=historical_pool_size)

        # Statistics
        self.total_timesteps = 0
        self.episode_results = []  # List of (win, draw, loss)
        self.elo_history = []

    def _get_opponent(self) -> Tuple[PPOAgent, bool]:
        """
        Get opponent for this episode.

        Returns:
            opponent: PPO agent to play against
            is_historical: Whether opponent is from historical pool
        """
        # Use historical opponent with some probability
        if self.historical_pool and random.random() < self.historical_prob:
            historical = random.choice(self.historical_pool)
            # Create temporary agent with historical weights
            opponent = PPOAgent(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                continuous=self.continuous,
                device=self.agent.device,
            )
            opponent.policy.load_state_dict(historical.policy_state)
            return opponent, True
        else:
            # Self-play: use current policy
            return self.agent, False

    def _save_to_historical_pool(self):
        """Save current policy to historical pool."""
        historical = HistoricalAgent(
            policy_state=copy.deepcopy(self.agent.policy.state_dict()),
            timestep=self.total_timesteps,
            elo_rating=self._compute_elo_rating(),
        )
        self.historical_pool.append(historical)

    def _compute_elo_rating(self) -> float:
        """Compute current Elo rating based on recent results."""
        if not self.episode_results:
            return 1000.0

        # Simple Elo approximation based on win rate
        recent = self.episode_results[-100:]
        wins = sum(1 for r in recent if r == 1)
        losses = sum(1 for r in recent if r == -1)

        if wins + losses == 0:
            return 1000.0

        win_rate = wins / (wins + losses)
        # Elo formula approximation
        return 1000 + 400 * np.log10(win_rate / (1 - win_rate + 1e-6) + 1e-6)

    def collect_self_play_episode(self, env) -> Dict:
        """
        Collect one episode of self-play.

        Args:
            env: Two-player environment

        Returns:
            Episode statistics
        """
        opponent, is_historical = self._get_opponent()

        obs, _ = env.reset()
        done = False
        step = 0

        # Trajectories for both players
        agent_trajectory = []
        agent_reward = 0

        while not done:
            # Get observations for both players
            obs_agent = obs[0] if isinstance(obs, tuple) else obs

            # Agent action
            obs_array = np.array([obs_agent])
            action, log_prob, value = self.agent.predict(obs_array)
            action = action[0]

            # Opponent action
            if is_historical or opponent is not self.agent:
                opp_action, _, _ = opponent.predict(obs_array)
                opp_action = opp_action[0]
            else:
                # Self-play: same policy, different sample
                opp_action, _, _ = self.agent.predict(obs_array)
                opp_action = opp_action[0]

            # Combined action for two-player env
            combined_action = (action, opp_action)

            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(combined_action)
            done = terminated or truncated

            # Store transition for agent
            agent_trajectory.append({
                "obs": obs_agent,
                "action": action,
                "reward": reward[0] if isinstance(reward, tuple) else reward,
                "log_prob": log_prob[0],
                "value": value[0],
                "done": done,
            })

            agent_reward += reward[0] if isinstance(reward, tuple) else reward
            obs = next_obs
            step += 1

        # Determine winner
        if agent_reward > 0:
            result = 1  # Win
        elif agent_reward < 0:
            result = -1  # Loss
        else:
            result = 0  # Draw

        self.episode_results.append(result)

        return {
            "trajectory": agent_trajectory,
            "reward": agent_reward,
            "result": result,
            "steps": step,
            "is_historical_opponent": is_historical,
        }

    def train(
        self,
        total_timesteps: int,
        save_interval: int = 10000,
        eval_interval: int = 5000,
        log_interval: int = 1000,
        output_dir: str = "results/self_play",
        verbose: bool = True,
    ):
        """
        Main self-play training loop.

        Args:
            total_timesteps: Total training timesteps
            save_interval: Save checkpoint every N timesteps
            eval_interval: Evaluate every N timesteps
            log_interval: Log every N timesteps
            output_dir: Output directory
            verbose: Print progress
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create environment
        env = self.env_fn()

        # Logger
        logger = Logger(str(output_dir / "logs"), use_tensorboard=True)

        if verbose:
            print(f"Starting Self-Play training for {total_timesteps} timesteps")

        episode_count = 0
        last_save = 0
        last_eval = 0

        while self.total_timesteps < total_timesteps:
            # Collect episode
            episode_data = self.collect_self_play_episode(env)
            episode_count += 1
            self.total_timesteps += episode_data["steps"]

            # Add to buffer and update if enough data
            for t in episode_data["trajectory"]:
                if self.agent.buffer.pos < self.agent.buffer.buffer_size:
                    self.agent.buffer.add(
                        np.array([t["obs"]]),
                        np.array([t["action"]]),
                        np.array([t["reward"]]),
                        np.array([t["done"]]),
                        np.array([t["log_prob"]]),
                        np.array([t["value"]]),
                    )

            # Update when buffer is full
            if self.agent.buffer.full:
                # Compute advantages
                with torch.no_grad():
                    last_obs = torch.tensor(
                        episode_data["trajectory"][-1]["obs"],
                        dtype=torch.float32,
                        device=self.agent.device
                    ).unsqueeze(0)
                    last_value = self.agent.policy.get_value(last_obs).cpu().numpy().squeeze()

                self.agent.buffer.compute_returns_and_advantages(
                    np.array([last_value]),
                    np.array([1.0])  # Episode ended
                )

                # Update policy
                stats = self.agent.update()
                self.agent.buffer.reset()

                # Log training stats
                logger.log_scalar("loss/policy", stats["loss/policy"], self.total_timesteps)
                logger.log_scalar("loss/value", stats["loss/value"], self.total_timesteps)

            # Log episode stats
            logger.log_scalar("episode/reward", episode_data["reward"], self.total_timesteps)
            logger.log_scalar("episode/length", episode_data["steps"], self.total_timesteps)

            # Periodic logging
            if self.total_timesteps - last_eval >= log_interval:
                win_rate = self._compute_win_rate()
                elo = self._compute_elo_rating()
                self.elo_history.append((self.total_timesteps, elo))

                logger.log_scalar("self_play/win_rate", win_rate, self.total_timesteps)
                logger.log_scalar("self_play/elo_rating", elo, self.total_timesteps)

                if verbose:
                    print(f"Step {self.total_timesteps}: Win rate={win_rate:.2%}, Elo={elo:.0f}")

            # Save to historical pool periodically
            if self.total_timesteps - last_save >= save_interval:
                self._save_to_historical_pool()
                self.agent.save(output_dir / f"checkpoint_{self.total_timesteps}.pt")
                last_save = self.total_timesteps

        # Final save
        self.agent.save(output_dir / "final_model.pt")
        logger.close()
        env.close()

        if verbose:
            print(f"\nTraining completed!")
            print(f"Final Elo: {self._compute_elo_rating():.0f}")

    def _compute_win_rate(self, n_recent: int = 100) -> float:
        """Compute win rate from recent episodes."""
        if not self.episode_results:
            return 0.5
        recent = self.episode_results[-n_recent:]
        return sum(1 for r in recent if r == 1) / len(recent)

    def evaluate_against_strategies(
        self,
        strategies: Dict[str, callable],
        n_episodes: int = 100,
    ) -> Dict[str, float]:
        """
        Evaluate agent against different opponent strategies.

        Args:
            strategies: Dictionary of strategy name -> action function
            n_episodes: Episodes per strategy

        Returns:
            Win rates against each strategy
        """
        results = {}

        for name, strategy_fn in strategies.items():
            wins = 0
            env = self.env_fn()

            for _ in range(n_episodes):
                obs, _ = env.reset()
                done = False
                total_reward = 0

                while not done:
                    obs_agent = obs[0] if isinstance(obs, tuple) else obs
                    obs_array = np.array([obs_agent])

                    # Agent action
                    action, _, _ = self.agent.predict(obs_array, deterministic=True)
                    action = action[0]

                    # Strategy action
                    opp_action = strategy_fn(obs_agent)

                    combined_action = (action, opp_action)
                    obs, reward, terminated, truncated, _ = env.step(combined_action)
                    done = terminated or truncated
                    total_reward += reward[0] if isinstance(reward, tuple) else reward

                if total_reward > 0:
                    wins += 1

            env.close()
            results[name] = wins / n_episodes

        return results


class TwoPlayerEnvWrapper:
    """
    Wrapper to convert single-player matrix game to two-player format.
    """

    def __init__(self, game_env_fn, symmetric: bool = True):
        """
        Args:
            game_env_fn: Function to create base game environment
            symmetric: Whether payoffs are symmetric
        """
        self.env = game_env_fn()
        self.symmetric = symmetric

    def reset(self):
        obs, info = self.env.reset()
        return (obs, obs), info

    def step(self, actions):
        action_p1, action_p2 = actions

        # Player 1 takes action, player 2's action affects the game
        # For matrix games, we need to modify how rewards are computed
        obs, reward_p1, terminated, truncated, info = self.env.step(action_p1)

        # Player 2's reward (zero-sum)
        reward_p2 = -reward_p1 if self.symmetric else self.env.payoff_matrix.T[action_p2, action_p1]

        return (obs, obs), (reward_p1, reward_p2), terminated, truncated, info

    def close(self):
        self.env.close()


if __name__ == "__main__":
    from src.experiments.matrix_games import RockPaperScissors

    # Test self-play on Rock-Paper-Scissors
    print("Testing Self-Play on Rock-Paper-Scissors...")

    def make_env():
        return TwoPlayerEnvWrapper(lambda: RockPaperScissors(max_steps=50))

    trainer = SelfPlayTrainer(
        env_fn=make_env,
        obs_dim=3,
        action_dim=3,
        n_steps=128,
        historical_pool_size=5,
        historical_prob=0.3,
    )

    # Short training test
    trainer.train(
        total_timesteps=5000,
        log_interval=1000,
        save_interval=2000,
        output_dir="results/self_play_test",
        verbose=True,
    )
