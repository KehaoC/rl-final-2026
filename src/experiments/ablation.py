"""
Ablation Study Experiments

Systematic analysis of PPO hyperparameters and design choices:
1. Clip ratio sensitivity
2. GAE lambda effect
3. Number of epochs
4. Batch size
5. Network architecture
6. Algorithm comparison (PPO-Clip vs PPO-KL vs A2C)
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import asdict
import itertools

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.experiments.run_experiments import (
    ExperimentConfig,
    run_single_experiment,
    run_ablation_study,
    run_multi_seed_experiment,
)


def run_clip_ratio_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to PPO clip ratio (epsilon).

    Tests: [0.1, 0.2, 0.3, 0.4]
    Hypothesis: 0.2 is optimal; too small limits learning, too large causes instability
    """
    base_config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
    )

    return run_ablation_study(
        base_config,
        param_name="clip_ratio",
        param_values=[0.1, 0.2, 0.3, 0.4],
        n_seeds=n_seeds,
        output_dir=output_dir,
    )


def run_gae_lambda_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to GAE lambda.

    Tests: [0.9, 0.95, 0.99, 1.0]
    Hypothesis: 0.95 balances bias-variance; 1.0 = Monte Carlo (high variance)
    """
    base_config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
    )

    return run_ablation_study(
        base_config,
        param_name="gae_lambda",
        param_values=[0.9, 0.95, 0.99, 1.0],
        n_seeds=n_seeds,
        output_dir=output_dir,
    )


def run_n_epochs_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to number of optimization epochs.

    Tests: [3, 5, 10, 20]
    Hypothesis: Too many epochs leads to overfitting on collected data
    """
    base_config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
    )

    return run_ablation_study(
        base_config,
        param_name="n_epochs",
        param_values=[3, 5, 10, 20],
        n_seeds=n_seeds,
        output_dir=output_dir,
    )


def run_batch_size_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to minibatch size.

    Tests: [32, 64, 128, 256]
    Hypothesis: Larger batches reduce gradient variance but may need more updates
    """
    base_config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
    )

    return run_ablation_study(
        base_config,
        param_name="batch_size",
        param_values=[32, 64, 128, 256],
        n_seeds=n_seeds,
        output_dir=output_dir,
    )


def run_learning_rate_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to learning rate.

    Tests: [1e-4, 3e-4, 1e-3, 3e-3]
    Hypothesis: 3e-4 is sweet spot; too high causes instability
    """
    base_config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
    )

    return run_ablation_study(
        base_config,
        param_name="lr",
        param_values=[1e-4, 3e-4, 1e-3, 3e-3],
        n_seeds=n_seeds,
        output_dir=output_dir,
    )


def run_network_architecture_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to network architecture.

    Tests different hidden layer configurations and activations.
    """
    architectures = [
        {"hidden_sizes": [64, 64], "activation": "tanh"},      # Paper default
        {"hidden_sizes": [256, 256], "activation": "relu"},    # Larger
        {"hidden_sizes": [64, 64, 64], "activation": "relu"},  # Deeper
        {"hidden_sizes": [128], "activation": "tanh"},         # Single layer
    ]

    output_dir = Path(output_dir) / "network_architecture"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for arch in architectures:
        arch_name = f"{arch['hidden_sizes']}_{arch['activation']}"
        print(f"\nTesting architecture: {arch_name}")

        seed_results = []
        for seed in range(n_seeds):
            config = ExperimentConfig(
                env_id=env_id,
                hidden_sizes=arch["hidden_sizes"],
                activation=arch["activation"],
                seed=42 + seed,
                total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
            )

            result = run_single_experiment(
                config,
                output_dir=str(output_dir),
                exp_name=f"{arch_name}_seed{config.seed}",
                verbose=False,
            )
            seed_results.append(result.final_mean_reward)
            print(f"  Seed {seed}: {result.final_mean_reward:.2f}")

        results[arch_name] = {
            "mean_reward": np.mean(seed_results),
            "std_reward": np.std(seed_results),
            "all_rewards": seed_results,
        }

    # Save results
    with open(output_dir / "summary.json", "w") as f:
        json.dump({k: {"mean": v["mean_reward"], "std": v["std_reward"]}
                   for k, v in results.items()}, f, indent=2)

    return results


def run_entropy_coef_ablation(
    env_id: str = "CartPole-v1",
    n_seeds: int = 5,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Analyze sensitivity to entropy coefficient.

    Tests: [0.0, 0.001, 0.01, 0.1]
    Hypothesis: Some entropy bonus helps exploration; too much prevents convergence
    """
    base_config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=100000 if env_id == "CartPole-v1" else 500000,
    )

    return run_ablation_study(
        base_config,
        param_name="entropy_coef",
        param_values=[0.0, 0.001, 0.01, 0.1],
        n_seeds=n_seeds,
        output_dir=output_dir,
    )


def plot_ablation_results(
    results: Dict,
    param_name: str,
    output_path: str,
    figsize: tuple = (10, 6),
):
    """
    Create publication-quality ablation plot.

    Args:
        results: Ablation results dictionary
        param_name: Name of varied parameter
        output_path: Path to save figure
    """
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, ax = plt.subplots(figsize=figsize)

    # Extract data
    param_values = list(results.keys())
    means = [results[p]["mean_reward"] for p in param_values]
    stds = [results[p]["std_reward"] for p in param_values]

    # Bar plot with error bars
    x = np.arange(len(param_values))
    bars = ax.bar(x, means, yerr=stds, capsize=5, alpha=0.7,
                  color=sns.color_palette("husl", len(param_values)))

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name.replace("_", " ").title(), fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title(f"Sensitivity Analysis: {param_name.replace('_', ' ').title()}", fontsize=14)

    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.annotate(f'{mean:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_all_ablations_heatmap(
    all_results: Dict[str, Dict],
    env_id: str,
    output_path: str,
):
    """
    Create heatmap of all ablation results.

    Args:
        all_results: Dictionary of {param_name: results}
        env_id: Environment ID for title
        output_path: Path to save figure
    """
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, ax = plt.subplots(figsize=(12, 8))

    # Prepare data for heatmap
    param_names = list(all_results.keys())
    data = []
    labels = []

    for param_name, results in all_results.items():
        param_values = list(results.keys())
        means = [results[p]["mean_reward"] for p in param_values]
        data.append(means)
        labels.append([f"{param_name}={v}" for v in param_values])

    # Normalize for visualization
    data = np.array(data)
    data_norm = (data - data.min(axis=1, keepdims=True)) / (data.max(axis=1, keepdims=True) - data.min(axis=1, keepdims=True) + 1e-8)

    # Create heatmap
    im = ax.imshow(data_norm, cmap='RdYlGn', aspect='auto')

    # Labels
    ax.set_yticks(range(len(param_names)))
    ax.set_yticklabels(param_names)

    # X-axis: max number of values
    max_len = max(len(list(all_results[p].keys())) for p in param_names)
    ax.set_xticks(range(max_len))

    # Add text annotations
    for i, param_name in enumerate(param_names):
        param_values = list(all_results[param_name].keys())
        for j, val in enumerate(param_values):
            mean = all_results[param_name][val]["mean_reward"]
            text = ax.text(j, i, f'{mean:.0f}',
                          ha="center", va="center", color="black", fontsize=9)

    ax.set_title(f"Hyperparameter Sensitivity Analysis: {env_id}", fontsize=14)
    plt.colorbar(im, ax=ax, label='Normalized Performance')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def run_all_ablations(
    env_id: str = "CartPole-v1",
    n_seeds: int = 3,
    output_dir: str = "results/ablation",
) -> Dict:
    """
    Run all ablation studies.

    Args:
        env_id: Environment to test
        n_seeds: Seeds per configuration
        output_dir: Output directory

    Returns:
        All ablation results
    """
    output_dir = Path(output_dir) / env_id
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    ablation_fns = [
        ("clip_ratio", run_clip_ratio_ablation),
        ("gae_lambda", run_gae_lambda_ablation),
        ("n_epochs", run_n_epochs_ablation),
        ("batch_size", run_batch_size_ablation),
        ("lr", run_learning_rate_ablation),
        ("entropy_coef", run_entropy_coef_ablation),
    ]

    for param_name, ablation_fn in ablation_fns:
        print(f"\n{'='*60}")
        print(f"Running ablation: {param_name}")
        print(f"{'='*60}")

        results = ablation_fn(
            env_id=env_id,
            n_seeds=n_seeds,
            output_dir=str(output_dir),
        )
        all_results[param_name] = results

        # Plot individual ablation
        plot_ablation_results(
            results,
            param_name,
            str(output_dir / f"{param_name}_ablation.png"),
        )

    # Plot combined heatmap
    plot_all_ablations_heatmap(
        all_results,
        env_id,
        str(output_dir / "all_ablations_heatmap.png"),
    )

    # Save summary
    summary = {
        param: {str(k): {"mean": v["mean_reward"], "std": v["std_reward"]}
                for k, v in results.items()}
        for param, results in all_results.items()
    }

    with open(output_dir / "ablation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return all_results


def run_quick_ablation_demo(env_id: str = "CartPole-v1"):
    """Quick demo with reduced seeds and timesteps."""
    print("Running quick ablation demo...")

    config = ExperimentConfig(
        env_id=env_id,
        total_timesteps=50000,
        n_envs=4,
    )

    # Just test clip ratio with 2 seeds
    results = run_ablation_study(
        config,
        param_name="clip_ratio",
        param_values=[0.1, 0.2, 0.3],
        n_seeds=2,
        output_dir="results/ablation_demo",
    )

    print("\nResults:")
    for val, res in results.items():
        print(f"  clip_ratio={val}: {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--env", type=str, default="CartPole-v1")
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default="results/ablation")
    parser.add_argument("--quick", action="store_true", help="Run quick demo")

    args = parser.parse_args()

    if args.quick:
        run_quick_ablation_demo(args.env)
    else:
        run_all_ablations(args.env, args.n_seeds, args.output_dir)
