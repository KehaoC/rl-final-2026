#!/usr/bin/env python3
"""
Figure Generation Script for PPO Reproduction Report

Generates publication-quality figures:
1. Learning curves (single and multi-environment comparison)
2. Hyperparameter sensitivity heatmaps
3. Algorithm comparison bar charts
4. Game theory strategy distributions
5. Nash equilibrium convergence plots
"""

import argparse
import json
import sys
from pathlib import Path
from glob import glob

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 150


def smooth(values, weight: float = 0.9) -> np.ndarray:
    """Exponential moving average smoothing."""
    values = np.asarray(values)
    if len(values) == 0:
        return values
    smoothed = np.zeros_like(values)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = weight * smoothed[i-1] + (1 - weight) * values[i]
    return smoothed


def load_tensorboard_data(log_dir: str) -> dict:
    """Load training data from TensorBoard logs."""
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()

    data = {}
    for tag in event_acc.Tags().get("scalars", []):
        events = event_acc.Scalars(tag)
        data[tag] = {
            "steps": np.array([e.step for e in events]),
            "values": np.array([e.value for e in events]),
        }

    return data


def plot_learning_curve_single(
    log_dir: str,
    output_path: str,
    title: str = None,
    smooth_weight: float = 0.9,
    target_reward: float = None,
):
    """Plot learning curve for a single experiment."""
    data = load_tensorboard_data(log_dir)

    fig, ax = plt.subplots(figsize=(10, 6))

    if "rollout/mean_reward" in data:
        steps = data["rollout/mean_reward"]["steps"]
        rewards = data["rollout/mean_reward"]["values"]
        smoothed = smooth(rewards, smooth_weight)

        ax.plot(steps, rewards, alpha=0.3, color='#2E86AB', label='Raw', linewidth=1)
        ax.plot(steps, smoothed, color='#2E86AB', linewidth=2, label='Smoothed (EMA)')

        if target_reward is not None:
            ax.axhline(y=target_reward, color='#E94F37', linestyle='--',
                       linewidth=2, label=f'Target: {target_reward}')

    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title(title or "Learning Curve")
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_multi_environment_comparison(
    log_dirs: dict,  # {env_name: [log_dir1, log_dir2, ...]}
    output_path: str,
    targets: dict = None,  # {env_name: target_reward}
):
    """Plot comparison of learning curves across multiple environments."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    colors = sns.color_palette("husl", len(log_dirs))

    for idx, (env_name, dirs) in enumerate(log_dirs.items()):
        if idx >= 4:
            break

        ax = axes[idx]

        # Load and aggregate data from multiple seeds
        all_steps = []
        all_rewards = []

        for log_dir in dirs:
            try:
                data = load_tensorboard_data(log_dir)
                if "rollout/mean_reward" in data:
                    all_steps.append(data["rollout/mean_reward"]["steps"])
                    all_rewards.append(data["rollout/mean_reward"]["values"])
            except Exception as e:
                print(f"Warning: Could not load {log_dir}: {e}")

        if all_rewards:
            # Interpolate to common x-axis
            min_len = min(len(r) for r in all_rewards)
            all_rewards = [r[:min_len] for r in all_rewards]
            steps = all_steps[0][:min_len]

            rewards_array = np.array(all_rewards)
            mean_rewards = np.mean(rewards_array, axis=0)
            std_rewards = np.std(rewards_array, axis=0)
            smoothed_mean = smooth(mean_rewards.tolist(), 0.9)

            ax.fill_between(steps, mean_rewards - std_rewards, mean_rewards + std_rewards,
                            alpha=0.2, color=colors[idx])
            ax.plot(steps, smoothed_mean, color=colors[idx], linewidth=2,
                    label=f'{env_name} ({len(dirs)} seeds)')

            if targets and env_name in targets:
                ax.axhline(y=targets[env_name], color='red', linestyle='--',
                           linewidth=1.5, alpha=0.7, label=f'Target: {targets[env_name]}')

        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Mean Reward")
        ax.set_title(env_name)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(len(log_dirs), 4):
        axes[idx].set_visible(False)

    plt.suptitle("PPO Learning Curves Across Environments", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_hyperparameter_sensitivity(
    results_file: str,
    output_path: str,
):
    """Plot hyperparameter sensitivity from ablation study results."""
    with open(results_file, 'r') as f:
        results = json.load(f)

    param_name = results.get("param_name", "Parameter")
    param_values = results.get("param_values", [])
    param_results = results.get("results", {})

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(param_values))
    means = [param_results[str(v)]["mean_reward"] for v in param_values]
    stds = [param_results[str(v)]["std_reward"] for v in param_values]

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(param_values)))

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.8, edgecolor='black')

    # Add value labels
    for bar, mean in zip(bars, means):
        ax.annotate(f'{mean:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name.replace("_", " ").title())
    ax.set_ylabel("Mean Reward")
    ax.set_title(f"Hyperparameter Sensitivity: {param_name.replace('_', ' ').title()}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_algorithm_comparison(
    results: dict,  # {algorithm_name: {"mean": float, "std": float}}
    output_path: str,
    title: str = "Algorithm Comparison",
):
    """Plot comparison bar chart of different algorithms."""
    fig, ax = plt.subplots(figsize=(10, 6))

    algorithms = list(results.keys())
    means = [results[a]["mean"] for a in algorithms]
    stds = [results[a]["std"] for a in algorithms]

    x = np.arange(len(algorithms))
    colors = sns.color_palette("Set2", len(algorithms))

    bars = ax.bar(x, means, yerr=stds, capsize=6, color=colors, alpha=0.85,
                  edgecolor='black', linewidth=1.5)

    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        ax.annotate(f'{mean:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, rotation=15, ha='right')
    ax.set_ylabel("Mean Reward")
    ax.set_title(title)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_nash_equilibrium_analysis(
    results: dict,
    game_name: str,
    output_path: str,
):
    """Plot Nash equilibrium convergence analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Strategy distribution comparison
    ax1 = axes[0]
    nash_eq = results["nash_equilibrium"]
    empirical = results["all_results"][0]["empirical_distribution"]
    n_actions = len(nash_eq)

    x = np.arange(n_actions)
    width = 0.35

    bars1 = ax1.bar(x - width/2, nash_eq, width, label='Nash Equilibrium',
                    color='#2E86AB', alpha=0.8, edgecolor='black')
    bars2 = ax1.bar(x + width/2, empirical, width, label='Learned Policy',
                    color='#E94F37', alpha=0.8, edgecolor='black')

    ax1.set_ylabel('Probability')
    ax1.set_title(f'{game_name}: Strategy Distribution')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Action {i}' for i in range(n_actions)])
    ax1.legend()
    ax1.set_ylim(0, 1)

    # Right: L2 distance across seeds
    ax2 = axes[1]
    l2_distances = [r["l2_distance"] for r in results["all_results"]]

    ax2.bar(range(len(l2_distances)), l2_distances, color='#44AF69', alpha=0.8, edgecolor='black')
    ax2.axhline(y=np.mean(l2_distances), color='red', linestyle='--',
                label=f'Mean: {np.mean(l2_distances):.4f}', linewidth=2)
    ax2.set_xlabel('Seed')
    ax2.set_ylabel('L2 Distance to Nash')
    ax2.set_title(f'{game_name}: Convergence to Nash Equilibrium')
    ax2.legend()

    plt.suptitle(f'Nash Equilibrium Analysis: {game_name}', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_ipd_cooperation_rates(
    results: dict,  # {opponent_strategy: {"avg_cooperation_rate": float}}
    output_path: str,
):
    """Plot cooperation rates in Iterated Prisoner's Dilemma."""
    fig, ax = plt.subplots(figsize=(10, 6))

    strategies = list(results.keys())
    coop_rates = [results[s]["avg_cooperation_rate"] * 100 for s in strategies]

    colors = plt.cm.RdYlGn(np.array(coop_rates) / 100)

    bars = ax.barh(strategies, coop_rates, color=colors, edgecolor='black', linewidth=1.5)

    # Add value labels
    for bar, rate in zip(bars, coop_rates):
        ax.annotate(f'{rate:.1f}%',
                    xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                    xytext=(5, 0), textcoords="offset points",
                    ha='left', va='center', fontsize=11, fontweight='bold')

    ax.set_xlabel('Cooperation Rate (%)')
    ax.set_title('Agent Cooperation Rate vs Different Opponents')
    ax.set_xlim(0, 105)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_loss_curves(log_dir: str, output_path: str, title: str = None):
    """Plot training loss curves (policy, value, entropy)."""
    data = load_tensorboard_data(log_dir)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    loss_configs = [
        ("loss/policy", "Policy Loss", '#2E86AB'),
        ("loss/value", "Value Loss", '#E94F37'),
        ("loss/entropy", "Entropy", '#44AF69'),
    ]

    for ax, (key, label, color) in zip(axes, loss_configs):
        if key in data:
            steps = data[key]["steps"]
            values = data[key]["values"]
            smoothed = smooth(values.tolist(), 0.9)

            ax.plot(steps, values, alpha=0.3, color=color, linewidth=1)
            ax.plot(steps, smoothed, color=color, linewidth=2)
            ax.set_xlabel("Timesteps")
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.grid(True, alpha=0.3)

    plt.suptitle(title or "Training Losses", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate figures for PPO report")
    parser.add_argument("--log-dir", type=str, nargs="+", help="TensorBoard log directories")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf", "svg"])

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating figures...")
    print("=" * 60)

    if args.log_dir:
        for log_dir in args.log_dir:
            name = Path(log_dir).name
            plot_learning_curve_single(
                log_dir,
                str(output_dir / f"{name}_learning_curve.{args.format}"),
                title=f"Learning Curve: {name}"
            )
            plot_loss_curves(
                log_dir,
                str(output_dir / f"{name}_losses.{args.format}"),
                title=f"Training Losses: {name}"
            )
    else:
        # Find all available logs
        log_dirs = glob("results/logs/*")
        if log_dirs:
            print(f"Found {len(log_dirs)} log directories")
            for log_dir in log_dirs[:5]:  # Limit to 5
                name = Path(log_dir).name
                try:
                    plot_learning_curve_single(
                        log_dir,
                        str(output_dir / f"{name}_learning_curve.{args.format}"),
                    )
                except Exception as e:
                    print(f"Error processing {log_dir}: {e}")
        else:
            print("No log directories found. Run experiments first.")

    print(f"\nFigures saved to: {output_dir}")


if __name__ == "__main__":
    main()
