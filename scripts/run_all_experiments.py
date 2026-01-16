#!/usr/bin/env python3
"""
Main Experiment Runner

Runs all experiments for the PPO reproduction project:
1. Basic reproduction (CartPole, LunarLander, MuJoCo)
2. Ablation studies
3. Game theory extensions

Usage:
    python scripts/run_all_experiments.py --phase 1  # Basic reproduction
    python scripts/run_all_experiments.py --phase 2  # Ablation studies
    python scripts/run_all_experiments.py --phase 3  # Game theory
    python scripts/run_all_experiments.py --all      # All experiments
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym
import numpy as np


def check_environment(env_id: str) -> bool:
    """Check if an environment is available."""
    try:
        env = gym.make(env_id)
        env.close()
        return True
    except Exception as e:
        print(f"  {env_id}: Not available - {e}")
        return False


def check_all_environments():
    """Check availability of all required environments."""
    print("Checking environment availability...")
    print("=" * 60)

    environments = {
        "Discrete Control": [
            "CartPole-v1",
            "LunarLander-v3",
            "Acrobot-v1",
        ],
        "MuJoCo Continuous": [
            "HalfCheetah-v4",
            "Hopper-v4",
            "Walker2d-v4",
            "Ant-v4",
        ],
    }

    available = {}
    for category, envs in environments.items():
        print(f"\n{category}:")
        for env_id in envs:
            is_available = check_environment(env_id)
            available[env_id] = is_available
            status = "OK" if is_available else "MISSING"
            print(f"  {env_id}: {status}")

    return available


def run_phase1_basic_reproduction(n_seeds: int = 3):
    """
    Phase 1: Basic PPO Reproduction

    Targets:
    - CartPole-v1: >= 500 (perfect score)
    - LunarLander-v3: >= 200
    - HalfCheetah-v4: >= 2500 (if MuJoCo available)
    - Hopper-v4: >= 2000 (if MuJoCo available)
    """
    from src.experiments.run_experiments import ExperimentConfig, run_multi_seed_experiment

    print("\n" + "=" * 60)
    print("PHASE 1: BASIC REPRODUCTION")
    print("=" * 60)

    results = {}

    # CartPole
    print("\n--- CartPole-v1 ---")
    config = ExperimentConfig(
        env_id="CartPole-v1",
        total_timesteps=100000,
        n_envs=4,
        n_steps=256,
    )
    results["CartPole-v1"] = run_multi_seed_experiment(config, n_seeds=n_seeds)

    # LunarLander
    print("\n--- LunarLander-v3 ---")
    if check_environment("LunarLander-v3"):
        config = ExperimentConfig(
            env_id="LunarLander-v3",
            total_timesteps=500000,
            n_envs=8,
            n_steps=1024,
            lr=2.5e-4,
        )
        results["LunarLander-v3"] = run_multi_seed_experiment(config, n_seeds=n_seeds)

    # MuJoCo environments
    mujoco_envs = [
        ("HalfCheetah-v4", 1000000),
        ("Hopper-v4", 1000000),
    ]

    for env_id, timesteps in mujoco_envs:
        print(f"\n--- {env_id} ---")
        if check_environment(env_id):
            config = ExperimentConfig(
                env_id=env_id,
                total_timesteps=timesteps,
                n_envs=8,
                n_steps=2048,
                entropy_coef=0.0,  # Less entropy for continuous control
            )
            results[env_id] = run_multi_seed_experiment(config, n_seeds=n_seeds)
        else:
            print(f"  Skipping {env_id} (MuJoCo not available)")

    # Summary
    print("\n" + "=" * 60)
    print("PHASE 1 SUMMARY")
    print("=" * 60)

    targets = {
        "CartPole-v1": 500,
        "LunarLander-v3": 200,
        "HalfCheetah-v4": 2500,
        "Hopper-v4": 2000,
    }

    for env_id, result in results.items():
        target = targets.get(env_id, 0)
        mean = result["mean_reward"]
        achieved = "PASS" if mean >= target else "FAIL"
        print(f"{env_id}: {mean:.1f} (target: {target}) - {achieved}")

    return results


def run_phase2_ablation_studies(n_seeds: int = 3):
    """
    Phase 2: Ablation Studies

    - Hyperparameter sensitivity (clip_ratio, gae_lambda, etc.)
    - Network architecture comparison
    - Algorithm variants
    """
    from src.experiments.ablation import run_all_ablations

    print("\n" + "=" * 60)
    print("PHASE 2: ABLATION STUDIES")
    print("=" * 60)

    # Run on CartPole (fast)
    results_cartpole = run_all_ablations(
        env_id="CartPole-v1",
        n_seeds=n_seeds,
        output_dir="results/ablation",
    )

    # Optionally run on LunarLander
    if check_environment("LunarLander-v3"):
        print("\n--- Running ablation on LunarLander ---")
        results_lunar = run_all_ablations(
            env_id="LunarLander-v3",
            n_seeds=n_seeds,
            output_dir="results/ablation",
        )
    else:
        results_lunar = {}

    return {"CartPole-v1": results_cartpole, "LunarLander-v3": results_lunar}


def run_phase3_game_theory(n_seeds: int = 3):
    """
    Phase 3: Game Theory Extensions

    - Matrix game Nash equilibrium verification
    - Self-play PPO
    - Iterated Prisoner's Dilemma
    """
    from src.experiments.matrix_games import (
        RockPaperScissors,
        MatchingPennies,
        IteratedPrisonersDilemma,
        analyze_nash_convergence,
    )
    from src.experiments.run_experiments import ExperimentConfig, run_single_experiment
    from src.ppo import PPOAgent
    from src.envs import make_vec_env

    print("\n" + "=" * 60)
    print("PHASE 3: GAME THEORY EXTENSIONS")
    print("=" * 60)

    results = {}

    # 1. Rock-Paper-Scissors Nash Equilibrium
    print("\n--- Rock-Paper-Scissors Nash Equilibrium ---")
    rps_results = train_on_matrix_game(
        RockPaperScissors,
        game_name="RockPaperScissors",
        n_seeds=n_seeds,
    )
    results["RockPaperScissors"] = rps_results

    # 2. Matching Pennies
    print("\n--- Matching Pennies ---")
    mp_results = train_on_matrix_game(
        MatchingPennies,
        game_name="MatchingPennies",
        n_seeds=n_seeds,
    )
    results["MatchingPennies"] = mp_results

    # 3. Iterated Prisoner's Dilemma
    print("\n--- Iterated Prisoner's Dilemma ---")
    ipd_results = train_on_ipd(n_seeds=n_seeds)
    results["IteratedPrisonersDilemma"] = ipd_results

    return results


def train_on_matrix_game(game_class, game_name: str, n_seeds: int = 3):
    """Train PPO on a matrix game and analyze Nash convergence."""
    from src.ppo import PPOAgent
    from src.experiments.matrix_games import analyze_nash_convergence
    import torch

    results = []

    for seed in range(n_seeds):
        print(f"  Seed {seed}...")

        # Create environment
        env = game_class(opponent_strategy="uniform", max_steps=100)

        # Create agent
        agent = PPOAgent(
            obs_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            continuous=False,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            lr=3e-4,
        )

        # Training
        episode_rewards = []
        obs, _ = env.reset()

        for update in range(100):  # 100 updates
            agent.buffer.reset()

            for step in range(256):
                obs_array = np.array([obs])
                action, log_prob, value = agent.predict(obs_array)
                action = action[0]

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                agent.buffer.add(
                    np.array([obs]),
                    np.array([action]),
                    np.array([reward]),
                    np.array([done]),
                    np.array([log_prob[0]]),
                    np.array([value[0]]),
                )

                if done:
                    episode_rewards.append(info.get("episode", {}).get("r", reward))
                    obs, _ = env.reset()
                else:
                    obs = next_obs

            # Compute advantages
            with torch.no_grad():
                obs_tensor = torch.tensor(np.array([obs]), dtype=torch.float32, device=agent.device)
                last_value = agent.policy.get_value(obs_tensor).cpu().numpy().squeeze()
            agent.buffer.compute_returns_and_advantages(np.array([last_value]), np.array([float(done)]))

            # Update
            agent.update()

        # Analyze Nash convergence
        analysis = analyze_nash_convergence(agent, env, n_episodes=100)
        results.append(analysis)

        print(f"    L2 distance to Nash: {analysis['l2_distance']:.4f}")
        print(f"    Empirical dist: {analysis['empirical_distribution']}")

        env.close()

    # Aggregate
    avg_l2 = np.mean([r["l2_distance"] for r in results])
    print(f"\n  Average L2 distance to Nash: {avg_l2:.4f}")

    return {
        "all_results": results,
        "avg_nash_distance": avg_l2,
        "nash_equilibrium": results[0]["nash_equilibrium"],
    }


def train_on_ipd(n_seeds: int = 3):
    """Train PPO on Iterated Prisoner's Dilemma."""
    from src.ppo import PPOAgent
    from src.experiments.matrix_games import IteratedPrisonersDilemma
    import torch

    opponent_strategies = ["tit_for_tat", "always_cooperate", "always_defect", "random"]
    all_results = {}

    for opp_strategy in opponent_strategies:
        print(f"\n  Testing against {opp_strategy}...")

        seed_results = []
        for seed in range(n_seeds):
            env = IteratedPrisonersDilemma(opponent_strategy=opp_strategy, max_steps=200)

            agent = PPOAgent(
                obs_dim=env.observation_space.shape[0],
                action_dim=env.action_space.n,
                continuous=False,
                n_steps=256,
                batch_size=64,
                n_epochs=10,
                lr=3e-4,
            )

            # Training
            obs, _ = env.reset()
            total_reward = 0
            episodes = 0

            for update in range(50):
                agent.buffer.reset()

                for step in range(256):
                    obs_array = np.array([obs])
                    action, log_prob, value = agent.predict(obs_array)
                    action = action[0]

                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated

                    agent.buffer.add(
                        np.array([obs]),
                        np.array([action]),
                        np.array([reward]),
                        np.array([done]),
                        np.array([log_prob[0]]),
                        np.array([value[0]]),
                    )

                    total_reward += reward

                    if done:
                        episodes += 1
                        obs, _ = env.reset()
                    else:
                        obs = next_obs

                with torch.no_grad():
                    obs_tensor = torch.tensor(np.array([obs]), dtype=torch.float32, device=agent.device)
                    last_value = agent.policy.get_value(obs_tensor).cpu().numpy().squeeze()
                agent.buffer.compute_returns_and_advantages(np.array([last_value]), np.array([float(done)]))
                agent.update()

            # Evaluate cooperation rate
            env.reset()
            for _ in range(100):
                obs_array = np.array([env._get_observation()])
                action, _, _ = agent.predict(obs_array, deterministic=True)
                env.step(action[0])

            coop_rate = env.get_cooperation_rate()
            seed_results.append({
                "cooperation_rate": coop_rate["agent"],
                "avg_reward": total_reward / episodes if episodes > 0 else 0,
            })

            env.close()

        avg_coop = np.mean([r["cooperation_rate"] for r in seed_results])
        avg_reward = np.mean([r["avg_reward"] for r in seed_results])
        print(f"    Cooperation rate: {avg_coop:.2%}, Avg reward: {avg_reward:.2f}")

        all_results[opp_strategy] = {
            "avg_cooperation_rate": avg_coop,
            "avg_reward": avg_reward,
            "seed_results": seed_results,
        }

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Run PPO experiments")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], help="Phase to run")
    parser.add_argument("--all", action="store_true", help="Run all phases")
    parser.add_argument("--check-envs", action="store_true", help="Only check environments")
    parser.add_argument("--n-seeds", type=int, default=3, help="Number of seeds")

    args = parser.parse_args()

    if args.check_envs:
        check_all_environments()
        return

    if args.all or args.phase is None:
        phases = [1, 2, 3]
    else:
        phases = [args.phase]

    all_results = {}

    for phase in phases:
        if phase == 1:
            all_results["phase1"] = run_phase1_basic_reproduction(args.n_seeds)
        elif phase == 2:
            all_results["phase2"] = run_phase2_ablation_studies(args.n_seeds)
        elif phase == 3:
            all_results["phase3"] = run_phase3_game_theory(args.n_seeds)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
