#!/usr/bin/env python3
"""
Visualization Script for PPO Training Results

Creates publication-quality figures for the reproducibility report.

Usage:
    python scripts/visualize.py --log-dir results/logs/CartPole-v1_*
    python scripts/visualize.py --compare results/logs/CartPole-v1_* results/logs/LunarLander-v2_*
"""

import argparse
import os
import sys
from pathlib import Path
from glob import glob

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize training results")
    parser.add_argument("--log-dir", type=str, nargs="+", help="TensorBoard log directories")
    parser.add_argument("--compare", action="store_true", help="Compare multiple runs")
    parser.add_argument("--output-dir", type=str, default="results/figures", help="Output directory")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def load_tensorboard_data(log_dir: str) -> dict:
    """Load data from TensorBoard logs."""
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()

    data = {}
    for tag in event_acc.Tags()["scalars"]:
        events = event_acc.Scalars(tag)
        data[tag] = {
            "steps": [e.step for e in events],
            "values": [e.value for e in events],
        }

    return data


def smooth(values: list, weight: float = 0.9) -> np.ndarray:
    """Exponential moving average for smoothing."""
    smoothed = []
    last = values[0]
    for v in values:
        smoothed_val = last * weight + (1 - weight) * v
        smoothed.append(smoothed_val)
        last = smoothed_val
    return np.array(smoothed)


def plot_learning_curve(data: dict, title: str, output_path: str, smooth_weight: float = 0.9):
    """Plot learning curve with confidence band."""
    fig, ax = plt.subplots(figsize=(10, 6))

    if "rollout/mean_reward" in data:
        steps = np.array(data["rollout/mean_reward"]["steps"])
        rewards = np.array(data["rollout/mean_reward"]["values"])
        smoothed = smooth(rewards, smooth_weight)

        # Plot raw and smoothed
        ax.plot(steps, rewards, alpha=0.3, color='blue', label='Raw')
        ax.plot(steps, smoothed, color='blue', linewidth=2, label='Smoothed')

    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Episode Reward", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_loss_curves(data: dict, title: str, output_path: str):
    """Plot training loss curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Policy loss
    if "loss/policy" in data:
        ax = axes[0]
        steps = data["loss/policy"]["steps"]
        values = data["loss/policy"]["values"]
        ax.plot(steps, values)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Policy Loss")
        ax.set_title("Policy Loss")

    # Value loss
    if "loss/value" in data:
        ax = axes[1]
        steps = data["loss/value"]["steps"]
        values = data["loss/value"]["values"]
        ax.plot(steps, values)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Value Loss")
        ax.set_title("Value Loss")

    # Entropy
    if "loss/entropy" in data:
        ax = axes[2]
        steps = data["loss/entropy"]["steps"]
        values = data["loss/entropy"]["values"]
        ax.plot(steps, values)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Entropy")
        ax.set_title("Policy Entropy")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_comparison(all_data: dict, output_path: str):
    """Plot comparison of multiple runs."""
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(all_data)))

    for (name, data), color in zip(all_data.items(), colors):
        if "rollout/mean_reward" in data:
            steps = np.array(data["rollout/mean_reward"]["steps"])
            rewards = np.array(data["rollout/mean_reward"]["values"])
            smoothed = smooth(rewards, 0.9)

            ax.plot(steps, smoothed, color=color, linewidth=2, label=name)
            ax.fill_between(steps, rewards, smoothed, alpha=0.1, color=color)

    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Episode Reward", fontsize=12)
    ax.set_title("Training Comparison", fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_hyperparameter_sensitivity(results: dict, param_name: str, output_path: str):
    """Plot hyperparameter sensitivity analysis."""
    fig, ax = plt.subplots(figsize=(10, 6))

    param_values = list(results.keys())
    mean_rewards = [results[p]["mean_reward"] for p in param_values]
    std_rewards = [results[p]["std_reward"] for p in param_values]

    x = np.arange(len(param_values))
    ax.bar(x, mean_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name, fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title(f"Sensitivity Analysis: {param_name}", fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.log_dir:
        print("No log directories specified. Use --log-dir to specify directories.")
        return

    # Expand glob patterns
    log_dirs = []
    for pattern in args.log_dir:
        log_dirs.extend(glob(pattern))

    if not log_dirs:
        print(f"No log directories found matching: {args.log_dir}")
        return

    print(f"Found {len(log_dirs)} log directories")

    if args.compare and len(log_dirs) > 1:
        # Load all data for comparison
        all_data = {}
        for log_dir in log_dirs:
            name = Path(log_dir).name
            try:
                all_data[name] = load_tensorboard_data(log_dir)
                print(f"Loaded: {name}")
            except Exception as e:
                print(f"Error loading {log_dir}: {e}")

        if all_data:
            plot_comparison(all_data, output_dir / f"comparison.{args.format}")
    else:
        # Plot each run separately
        for log_dir in log_dirs:
            name = Path(log_dir).name
            try:
                data = load_tensorboard_data(log_dir)
                print(f"Loaded: {name}")

                # Learning curve
                plot_learning_curve(
                    data,
                    f"Learning Curve: {name}",
                    output_dir / f"{name}_learning_curve.{args.format}"
                )

                # Loss curves
                plot_loss_curves(
                    data,
                    f"Training Losses: {name}",
                    output_dir / f"{name}_losses.{args.format}"
                )

            except Exception as e:
                print(f"Error processing {log_dir}: {e}")

    print(f"\nFigures saved to: {output_dir}")


if __name__ == "__main__":
    main()
