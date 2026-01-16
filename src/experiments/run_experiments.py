"""
Experiment Runner for PPO Reproduction

Provides utilities for running single experiments and ablation studies
with multiple seeds for statistical significance.
"""

import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import itertools

import numpy as np
import torch
import yaml
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ppo import PPOAgent
from src.ppo.utils import set_seed, get_schedule, Logger
from src.envs import make_vec_env


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    env_id: str = "CartPole-v1"
    n_envs: int = 8
    total_timesteps: int = 100000
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    hidden_sizes: List[int] = None
    activation: str = "tanh"
    lr_schedule: str = "linear"
    seed: int = 42
    device: str = "auto"

    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [64, 64]


@dataclass
class ExperimentResult:
    """Result of a single experiment run."""
    config: Dict
    final_mean_reward: float
    final_std_reward: float
    best_reward: float
    training_time: float
    total_episodes: int
    reward_history: List[float]
    eval_history: List[Dict]


def run_single_experiment(
    config: ExperimentConfig,
    output_dir: str = "results",
    exp_name: Optional[str] = None,
    verbose: bool = True,
) -> ExperimentResult:
    """
    Run a single PPO experiment.

    Args:
        config: Experiment configuration
        output_dir: Directory to save results
        exp_name: Experiment name (auto-generated if None)
        verbose: Print progress

    Returns:
        ExperimentResult with training statistics
    """
    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if exp_name is None:
        exp_name = f"{config.env_id}_seed{config.seed}_{timestamp}"

    log_dir = Path(output_dir) / "logs" / exp_name
    checkpoint_dir = Path(output_dir) / "checkpoints" / exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Set seed
    set_seed(config.seed)

    # Create environment
    env = make_vec_env(config.env_id, n_envs=config.n_envs, seed=config.seed)
    obs, _ = env.reset()

    # Get dimensions
    obs_dim = env.observation_space.shape[0]
    if hasattr(env.action_space, "n"):
        action_dim = env.action_space.n
        continuous = False
    else:
        action_dim = env.action_space.shape[0]
        continuous = True

    if verbose:
        print(f"Environment: {config.env_id}")
        print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")
        print(f"Continuous: {continuous}")

    # Create agent
    agent = PPOAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=config.hidden_sizes,
        activation=config.activation,
        continuous=continuous,
        lr=config.lr,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_ratio=config.clip_ratio,
        value_coef=config.value_coef,
        entropy_coef=config.entropy_coef,
        max_grad_norm=config.max_grad_norm,
        n_epochs=config.n_epochs,
        batch_size=config.batch_size,
        n_steps=config.n_steps,
        n_envs=config.n_envs,
        device=config.device,
    )

    # Learning rate schedule
    lr_schedule = get_schedule(config.lr_schedule, config.lr)

    # Logger
    logger = Logger(str(log_dir), use_tensorboard=True)

    # Training loop
    n_updates = config.total_timesteps // (config.n_steps * config.n_envs)

    episode_rewards = []
    eval_history = []
    best_reward = -float("inf")
    start_time = time.time()

    if verbose:
        pbar = tqdm(range(n_updates), desc="Training")
    else:
        pbar = range(n_updates)

    for update in pbar:
        # Update learning rate
        progress = 1 - update / n_updates
        current_lr = lr_schedule(progress)
        agent.set_learning_rate(current_lr)

        # Collect rollout
        agent.buffer.reset()
        for step in range(config.n_steps):
            action, log_prob, value = agent.predict(obs)
            next_obs, reward, terminated, truncated, infos = env.step(action)
            done = np.logical_or(terminated, truncated)

            agent.buffer.add(obs, action, reward, done, log_prob, value)
            obs = next_obs

            # Track episodes
            for info in infos:
                if "episode" in info:
                    episode_rewards.append(info["episode"]["r"])
                    logger.log_episode(info["episode"]["r"], info["episode"]["l"])

        # Compute returns
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=agent.device)
            last_values = agent.policy.get_value(obs_tensor).cpu().numpy().squeeze(-1)
        agent.buffer.compute_returns_and_advantages(last_values, done.astype(np.float32))

        # Update
        stats = agent.update()
        agent.total_timesteps = (update + 1) * config.n_steps * config.n_envs

        # Log
        if episode_rewards:
            recent_rewards = episode_rewards[-100:]
            mean_reward = np.mean(recent_rewards)

            logger.log_scalar("rollout/mean_reward", mean_reward, agent.total_timesteps)
            for key, value in stats.items():
                logger.log_scalar(key, value, agent.total_timesteps)

            if mean_reward > best_reward:
                best_reward = mean_reward
                agent.save(checkpoint_dir / "best_model.pt")

            if verbose and hasattr(pbar, 'set_postfix'):
                pbar.set_postfix({"reward": f"{mean_reward:.1f}", "best": f"{best_reward:.1f}"})

        # Periodic evaluation
        if (update + 1) % 10 == 0:
            eval_result = evaluate_agent(agent, config.env_id, n_episodes=10)
            eval_history.append({
                "timestep": agent.total_timesteps,
                **eval_result
            })
            logger.log_scalar("eval/mean_reward", eval_result["mean_reward"], agent.total_timesteps)

    training_time = time.time() - start_time

    # Final evaluation
    final_eval = evaluate_agent(agent, config.env_id, n_episodes=20)

    # Save final model
    agent.save(checkpoint_dir / "final_model.pt")

    # Save config
    config_dict = asdict(config)
    config_dict["final_reward"] = final_eval["mean_reward"]
    config_dict["best_reward"] = best_reward

    with open(checkpoint_dir / "config.yaml", "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    logger.close()
    env.close()

    if verbose:
        print(f"\nTraining completed in {training_time/60:.1f} minutes")
        print(f"Final reward: {final_eval['mean_reward']:.2f} +/- {final_eval['std_reward']:.2f}")
        print(f"Best reward: {best_reward:.2f}")

    return ExperimentResult(
        config=config_dict,
        final_mean_reward=final_eval["mean_reward"],
        final_std_reward=final_eval["std_reward"],
        best_reward=best_reward,
        training_time=training_time,
        total_episodes=len(episode_rewards),
        reward_history=episode_rewards,
        eval_history=eval_history,
    )


def evaluate_agent(agent: PPOAgent, env_id: str, n_episodes: int = 10) -> Dict:
    """Evaluate agent on environment."""
    env = make_vec_env(env_id, n_envs=1, seed=9999)
    obs, _ = env.reset()

    episode_rewards = []
    episode_lengths = []
    current_reward = 0
    current_length = 0

    while len(episode_rewards) < n_episodes:
        action, _, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        current_reward += reward[0]
        current_length += 1

        if terminated[0] or truncated[0]:
            episode_rewards.append(current_reward)
            episode_lengths.append(current_length)
            current_reward = 0
            current_length = 0

    env.close()

    return {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
    }


def run_ablation_study(
    base_config: ExperimentConfig,
    param_name: str,
    param_values: List[Any],
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Run ablation study varying a single parameter.

    Args:
        base_config: Base experiment configuration
        param_name: Name of parameter to vary
        param_values: List of values to test
        n_seeds: Number of random seeds per configuration
        output_dir: Output directory

    Returns:
        Dictionary with results for each parameter value
    """
    output_dir = Path(output_dir) / param_name
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for param_value in param_values:
        print(f"\n{'='*60}")
        print(f"Testing {param_name} = {param_value}")
        print(f"{'='*60}")

        seed_results = []

        for seed in range(n_seeds):
            # Create config with varied parameter
            config = ExperimentConfig(**asdict(base_config))
            setattr(config, param_name, param_value)
            config.seed = base_config.seed + seed

            exp_name = f"{param_name}_{param_value}_seed{config.seed}"

            result = run_single_experiment(
                config,
                output_dir=str(output_dir),
                exp_name=exp_name,
                verbose=False,
            )
            seed_results.append(result)

            print(f"  Seed {seed}: reward = {result.final_mean_reward:.2f}")

        # Aggregate results
        final_rewards = [r.final_mean_reward for r in seed_results]
        results[param_value] = {
            "mean_reward": np.mean(final_rewards),
            "std_reward": np.std(final_rewards),
            "min_reward": np.min(final_rewards),
            "max_reward": np.max(final_rewards),
            "all_rewards": final_rewards,
            "seed_results": seed_results,
        }

        print(f"  Mean: {results[param_value]['mean_reward']:.2f} +/- {results[param_value]['std_reward']:.2f}")

    # Save results
    summary = {
        "param_name": param_name,
        "param_values": [str(v) for v in param_values],
        "results": {
            str(k): {
                "mean_reward": v["mean_reward"],
                "std_reward": v["std_reward"],
            }
            for k, v in results.items()
        },
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return results


def run_multi_seed_experiment(
    config: ExperimentConfig,
    n_seeds: int = 5,
    output_dir: str = "results",
    exp_name: str = None,
) -> Dict:
    """
    Run experiment with multiple seeds.

    Args:
        config: Experiment configuration
        n_seeds: Number of random seeds
        output_dir: Output directory
        exp_name: Base experiment name

    Returns:
        Aggregated results
    """
    if exp_name is None:
        exp_name = config.env_id

    results = []

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed + 1}/{n_seeds} ---")

        seed_config = ExperimentConfig(**asdict(config))
        seed_config.seed = config.seed + seed

        result = run_single_experiment(
            seed_config,
            output_dir=output_dir,
            exp_name=f"{exp_name}_seed{seed_config.seed}",
        )
        results.append(result)

    # Aggregate
    final_rewards = [r.final_mean_reward for r in results]

    summary = {
        "env_id": config.env_id,
        "n_seeds": n_seeds,
        "mean_reward": float(np.mean(final_rewards)),
        "std_reward": float(np.std(final_rewards)),
        "min_reward": float(np.min(final_rewards)),
        "max_reward": float(np.max(final_rewards)),
        "all_rewards": final_rewards,
    }

    print(f"\n{'='*60}")
    print(f"Multi-seed results for {config.env_id}:")
    print(f"  Mean: {summary['mean_reward']:.2f} +/- {summary['std_reward']:.2f}")
    print(f"  Range: [{summary['min_reward']:.2f}, {summary['max_reward']:.2f}]")

    return summary


if __name__ == "__main__":
    # Example: Run CartPole experiment
    config = ExperimentConfig(
        env_id="CartPole-v1",
        total_timesteps=100000,
        n_envs=4,
        n_steps=256,
    )

    result = run_single_experiment(config)
    print(f"\nResult: {result.final_mean_reward:.2f}")
