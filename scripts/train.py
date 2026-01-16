#!/usr/bin/env python3
"""
PPO Training Script

Usage:
    python scripts/train.py --env CartPole-v1 --total-timesteps 100000
    python scripts/train.py --config configs/default.yaml
"""

import argparse
import os
import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import yaml
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ppo import PPOAgent
from src.ppo.utils import set_seed, get_schedule, Logger
from src.envs import make_vec_env, DummyVecEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO agent")

    # Environment
    parser.add_argument("--env", type=str, default="CartPole-v1", help="Environment ID")
    parser.add_argument("--n-envs", type=int, default=8, help="Number of parallel environments")

    # Training
    parser.add_argument("--total-timesteps", type=int, default=1000000, help="Total training timesteps")
    parser.add_argument("--n-steps", type=int, default=2048, help="Steps per rollout per env")
    parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size")
    parser.add_argument("--n-epochs", type=int, default=10, help="Epochs per update")

    # Algorithm
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-ratio", type=float, default=0.2, help="PPO clip ratio")
    parser.add_argument("--value-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Max gradient norm")

    # Network
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 64], help="Hidden layer sizes")
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu"])

    # Learning rate schedule
    parser.add_argument("--lr-schedule", type=str, default="linear", choices=["linear", "constant"])

    # Logging
    parser.add_argument("--log-interval", type=int, default=1, help="Log every N updates")
    parser.add_argument("--save-interval", type=int, default=10, help="Save every N updates")
    parser.add_argument("--eval-interval", type=int, default=10, help="Evaluate every N updates")
    parser.add_argument("--n-eval-episodes", type=int, default=10, help="Evaluation episodes")

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu/cuda/auto)")
    parser.add_argument("--config", type=str, default=None, help="Config file path")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")

    args = parser.parse_args()

    # Load config file if provided
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        # Override with config values
        for key, value in config.get("env", {}).items():
            if hasattr(args, key.replace("-", "_")):
                setattr(args, key.replace("-", "_"), value)
        for key, value in config.get("algorithm", {}).items():
            if hasattr(args, key.replace("-", "_")):
                setattr(args, key.replace("-", "_"), value)
        for key, value in config.get("training", {}).items():
            if hasattr(args, key.replace("-", "_")):
                setattr(args, key.replace("-", "_"), value)
        for key, value in config.get("network", {}).items():
            if hasattr(args, key.replace("-", "_")):
                setattr(args, key.replace("-", "_"), value)

    return args


def evaluate(agent: PPOAgent, env_id: str, n_episodes: int = 10, seed: int = None) -> dict:
    """Evaluate agent on environment."""
    env = make_vec_env(env_id, n_envs=1, seed=seed)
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
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
    }


def train(args):
    """Main training function."""
    # Set up experiment name and directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = args.exp_name or f"{args.env}_{timestamp}"
    log_dir = Path(args.output_dir) / "logs" / exp_name
    checkpoint_dir = Path(args.output_dir) / "checkpoints" / exp_name

    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Set seed
    set_seed(args.seed)

    # Create environment
    print(f"Creating {args.n_envs} parallel environments: {args.env}")
    env = make_vec_env(args.env, n_envs=args.n_envs, seed=args.seed)
    obs, _ = env.reset()

    # Get environment dimensions
    obs_dim = env.observation_space.shape[0]
    if hasattr(env.action_space, "n"):
        action_dim = env.action_space.n
        continuous = False
    else:
        action_dim = env.action_space.shape[0]
        continuous = True

    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}, Continuous: {continuous}")

    # Create agent
    agent = PPOAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=args.hidden_sizes,
        activation=args.activation,
        continuous=continuous,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_ratio=args.clip_ratio,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        n_envs=args.n_envs,
        device=args.device,
    )

    print(f"Device: {agent.device}")
    print(f"Network: {args.hidden_sizes} with {args.activation} activation")

    # Learning rate schedule
    lr_schedule = get_schedule(args.lr_schedule, args.lr)

    # Logger
    logger = Logger(str(log_dir), use_tensorboard=True)

    # Training loop
    n_updates = args.total_timesteps // (args.n_steps * args.n_envs)
    print(f"\nStarting training for {args.total_timesteps} timesteps ({n_updates} updates)")
    print("=" * 60)

    episode_rewards = []
    episode_lengths = []
    start_time = time.time()
    best_reward = -float("inf")

    pbar = tqdm(range(n_updates), desc="Training")

    for update in pbar:
        # Update learning rate
        progress = 1 - update / n_updates
        current_lr = lr_schedule(progress)
        agent.set_learning_rate(current_lr)

        # Reset buffer for new rollout
        agent.buffer.reset()

        # Collect rollout
        for step in range(args.n_steps):
            action, log_prob, value = agent.predict(obs)
            next_obs, reward, terminated, truncated, infos = env.step(action)
            done = np.logical_or(terminated, truncated)

            agent.buffer.add(obs, action, reward, done, log_prob, value)
            obs = next_obs

            # Track episode statistics
            for info in infos:
                if "episode" in info:
                    episode_rewards.append(info["episode"]["r"])
                    episode_lengths.append(info["episode"]["l"])
                    logger.log_episode(info["episode"]["r"], info["episode"]["l"])

        # Compute returns and advantages
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=agent.device)
            last_values = agent.policy.get_value(obs_tensor).cpu().numpy().squeeze(-1)
        last_dones = done.astype(np.float32)
        agent.buffer.compute_returns_and_advantages(last_values, last_dones)

        # Update policy
        stats = agent.update()
        agent.total_timesteps = (update + 1) * args.n_steps * args.n_envs

        # Logging
        if (update + 1) % args.log_interval == 0 and episode_rewards:
            recent_rewards = episode_rewards[-100:]
            mean_reward = np.mean(recent_rewards)
            std_reward = np.std(recent_rewards)
            mean_length = np.mean(episode_lengths[-100:])

            # Log to tensorboard
            logger.log_scalar("rollout/mean_reward", mean_reward, agent.total_timesteps)
            logger.log_scalar("rollout/mean_length", mean_length, agent.total_timesteps)
            logger.log_scalar("rollout/std_reward", std_reward, agent.total_timesteps)

            for key, value in stats.items():
                logger.log_scalar(key, value, agent.total_timesteps)

            # Update progress bar
            pbar.set_postfix({
                "reward": f"{mean_reward:.1f}",
                "length": f"{mean_length:.0f}",
                "lr": f"{current_lr:.2e}",
            })

        # Evaluation
        if (update + 1) % args.eval_interval == 0:
            eval_stats = evaluate(agent, args.env, args.n_eval_episodes, seed=args.seed + 1000)

            logger.log_scalar("eval/mean_reward", eval_stats["mean_reward"], agent.total_timesteps)
            logger.log_scalar("eval/std_reward", eval_stats["std_reward"], agent.total_timesteps)

            # Save best model
            if eval_stats["mean_reward"] > best_reward:
                best_reward = eval_stats["mean_reward"]
                agent.save(checkpoint_dir / "best_model.pt")
                tqdm.write(f"  New best reward: {best_reward:.2f}")

        # Save checkpoint
        if (update + 1) % args.save_interval == 0:
            agent.save(checkpoint_dir / f"checkpoint_{agent.total_timesteps}.pt")

    # Final evaluation
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Total time: {(time.time() - start_time) / 60:.1f} minutes")

    final_stats = evaluate(agent, args.env, n_episodes=20, seed=args.seed + 2000)
    print(f"\nFinal evaluation ({20} episodes):")
    print(f"  Mean reward: {final_stats['mean_reward']:.2f} +/- {final_stats['std_reward']:.2f}")
    print(f"  Min/Max reward: {final_stats['min_reward']:.2f} / {final_stats['max_reward']:.2f}")
    print(f"  Mean length: {final_stats['mean_length']:.1f}")

    # Save final model
    agent.save(checkpoint_dir / "final_model.pt")
    print(f"\nModels saved to: {checkpoint_dir}")

    # Save training config
    config = vars(args)
    config["final_reward"] = final_stats["mean_reward"]
    config["best_reward"] = best_reward

    with open(checkpoint_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    logger.close()
    env.close()

    return final_stats


if __name__ == "__main__":
    args = parse_args()
    train(args)
