"""
Experiments Module

Contains experiment scripts for:
- Basic PPO reproduction (CartPole, LunarLander, MuJoCo)
- Ablation studies (hyperparameter sensitivity, network architecture)
- Game theory extensions (Self-Play, Matrix Games, Nash Equilibrium)
"""

from .run_experiments import (
    ExperimentConfig,
    ExperimentResult,
    run_single_experiment,
    run_ablation_study,
    run_multi_seed_experiment,
)
from .matrix_games import (
    MatrixGameEnv,
    RockPaperScissors,
    MatchingPennies,
    IteratedPrisonersDilemma,
    analyze_nash_convergence,
)
from .ablation import (
    run_clip_ratio_ablation,
    run_gae_lambda_ablation,
    run_n_epochs_ablation,
    run_all_ablations,
)

__all__ = [
    # Experiment running
    "ExperimentConfig",
    "ExperimentResult",
    "run_single_experiment",
    "run_ablation_study",
    "run_multi_seed_experiment",
    # Ablation studies
    "run_clip_ratio_ablation",
    "run_gae_lambda_ablation",
    "run_n_epochs_ablation",
    "run_all_ablations",
    # Matrix games
    "MatrixGameEnv",
    "RockPaperScissors",
    "MatchingPennies",
    "IteratedPrisonersDilemma",
    "analyze_nash_convergence",
]
