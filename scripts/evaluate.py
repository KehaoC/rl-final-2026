#!/usr/bin/env python3
"""
Evaluation and Visualization Script

Usage:
    python scripts/evaluate.py --checkpoint results/checkpoints/CartPole-v1/best_model.pt --env CartPole-v1
    python scripts/evaluate.py --checkpoint results/checkpoints/CartPole-v1/best_model.pt --env CartPole-v1 --render
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import gymnasium as gym
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ppo import PPOAgent


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained PPO agent")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--env", type=str, required=True, help="Environment ID")
    parser.add_argument("--n-episodes", type=int, default=100, help="Number of episodes")
    parser.add_argument("--render", action="store_true", help="Render environment")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy")
    parser.add_argument("--save-video", action="store_true", help="Save video of episodes")
    parser.add_argument("--video-dir", type=str, default="results/videos", help="Video output directory")
    return parser.parse_args()


def evaluate_agent(agent, env, n_episodes, deterministic=True):
    """Evaluate agent and return detailed statistics."""
    episode_rewards = []
    episode_lengths = []

    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0

        while not done:
            obs_array = np.array([obs])
            action, _, _ = agent.predict(obs_array, deterministic=deterministic)
            action = action[0]

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{n_episodes}: reward = {episode_reward:.2f}")

    return {
        "rewards": episode_rewards,
        "lengths": episode_lengths,
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
        "mean_length": np.mean(episode_lengths),
    }


def main():
    args = parse_args()

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    hp = checkpoint["hyperparameters"]

    # Create agent
    agent = PPOAgent(
        obs_dim=hp["obs_dim"],
        action_dim=hp["action_dim"],
        continuous=hp["continuous"],
        device="cpu",
    )
    agent.load(args.checkpoint)
    agent.policy.eval()

    # Create environment
    render_mode = "human" if args.render else None
    if args.save_video:
        render_mode = "rgb_array"

    env = gym.make(args.env, render_mode=render_mode)

    if args.save_video:
        from gymnasium.wrappers import RecordVideo
        video_dir = Path(args.video_dir) / args.env
        video_dir.mkdir(parents=True, exist_ok=True)
        env = RecordVideo(env, str(video_dir), episode_trigger=lambda x: x < 5)

    env.reset(seed=args.seed)

    # Evaluate
    print(f"\nEvaluating on {args.env} for {args.n_episodes} episodes...")
    print(f"Deterministic: {args.deterministic}")
    print("=" * 50)

    stats = evaluate_agent(agent, env, args.n_episodes, args.deterministic)

    print("\n" + "=" * 50)
    print("Evaluation Results:")
    print(f"  Mean reward: {stats['mean_reward']:.2f} +/- {stats['std_reward']:.2f}")
    print(f"  Min reward:  {stats['min_reward']:.2f}")
    print(f"  Max reward:  {stats['max_reward']:.2f}")
    print(f"  Mean length: {stats['mean_length']:.1f}")

    # Print reward distribution
    rewards = np.array(stats["rewards"])
    print(f"\nReward distribution:")
    print(f"  25th percentile: {np.percentile(rewards, 25):.2f}")
    print(f"  50th percentile: {np.percentile(rewards, 50):.2f}")
    print(f"  75th percentile: {np.percentile(rewards, 75):.2f}")
    print(f"  90th percentile: {np.percentile(rewards, 90):.2f}")

    env.close()

    if args.save_video:
        print(f"\nVideos saved to: {args.video_dir}")


if __name__ == "__main__":
    main()
