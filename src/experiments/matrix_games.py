"""
Matrix Game Environments for Game Theory Extensions

Implements simple matrix games to verify PPO's ability to learn Nash Equilibrium strategies:
- Rock-Paper-Scissors: Nash equilibrium is (1/3, 1/3, 1/3)
- Matching Pennies: Nash equilibrium is (0.5, 0.5)
- Iterated Prisoner's Dilemma: Tests emergence of cooperative strategies

These environments can be used to:
1. Verify PPO converges to theoretical Nash equilibrium in simple games
2. Study policy oscillation in competitive settings
3. Analyze emergence of Tit-for-Tat and other strategies in IPD
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any


class MatrixGameEnv(gym.Env):
    """
    Base class for two-player matrix games.

    The game is played between the learning agent and a fixed opponent.
    The opponent can use different strategies (uniform random, Nash equilibrium, etc.)
    """

    def __init__(
        self,
        payoff_matrix: np.ndarray,
        opponent_strategy: str = "uniform",
        max_steps: int = 100,
    ):
        """
        Args:
            payoff_matrix: Payoff matrix for player 1 (row player)
                Shape: (n_actions_p1, n_actions_p2)
            opponent_strategy: Strategy for player 2
                - "uniform": Uniform random
                - "nash": Nash equilibrium strategy
                - "best_response": Best response to agent's recent actions
            max_steps: Maximum steps per episode
        """
        super().__init__()

        self.payoff_matrix = payoff_matrix
        self.n_actions = payoff_matrix.shape[0]
        self.opponent_strategy = opponent_strategy
        self.max_steps = max_steps

        # Action and observation spaces
        self.action_space = spaces.Discrete(self.n_actions)
        # Observation: one-hot of opponent's last action (or zeros for first step)
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(self.n_actions,), dtype=np.float32
        )

        # State
        self.step_count = 0
        self.opponent_last_action = None
        self.agent_action_history = []
        self.opponent_action_history = []

        # Compute Nash equilibrium for analysis
        self.nash_equilibrium = self._compute_nash_equilibrium()

    def _compute_nash_equilibrium(self) -> np.ndarray:
        """Compute Nash equilibrium for symmetric zero-sum games."""
        # For simple symmetric games, Nash is often uniform
        # This is a simplified computation
        return np.ones(self.n_actions) / self.n_actions

    def _get_opponent_action(self) -> int:
        """Get opponent's action based on strategy."""
        if self.opponent_strategy == "uniform":
            return np.random.randint(self.n_actions)
        elif self.opponent_strategy == "nash":
            return np.random.choice(self.n_actions, p=self.nash_equilibrium)
        elif self.opponent_strategy == "best_response":
            if len(self.agent_action_history) < 10:
                return np.random.randint(self.n_actions)
            # Compute empirical distribution of agent's actions
            recent = self.agent_action_history[-20:]
            agent_dist = np.bincount(recent, minlength=self.n_actions) / len(recent)
            # Best response: maximize expected payoff for opponent (minimize for agent)
            expected_payoffs = -self.payoff_matrix.T @ agent_dist
            return np.argmax(expected_payoffs)
        else:
            raise ValueError(f"Unknown opponent strategy: {self.opponent_strategy}")

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        self.step_count = 0
        self.opponent_last_action = None
        self.agent_action_history = []
        self.opponent_action_history = []

        # Initial observation is zeros (no previous action)
        obs = np.zeros(self.n_actions, dtype=np.float32)
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        # Get opponent action
        opponent_action = self._get_opponent_action()

        # Compute reward from payoff matrix
        reward = self.payoff_matrix[action, opponent_action]

        # Update history
        self.agent_action_history.append(action)
        self.opponent_action_history.append(opponent_action)
        self.opponent_last_action = opponent_action
        self.step_count += 1

        # Create observation (one-hot of opponent's action)
        obs = np.zeros(self.n_actions, dtype=np.float32)
        obs[opponent_action] = 1.0

        # Check termination
        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "agent_action": action,
            "opponent_action": opponent_action,
            "payoff": reward,
        }

        return obs, reward, terminated, truncated, info

    def get_agent_policy_distribution(self) -> np.ndarray:
        """Get empirical distribution of agent's actions."""
        if not self.agent_action_history:
            return np.ones(self.n_actions) / self.n_actions
        return np.bincount(self.agent_action_history, minlength=self.n_actions) / len(self.agent_action_history)

    def get_nash_distance(self) -> float:
        """Compute distance from agent's empirical distribution to Nash equilibrium."""
        agent_dist = self.get_agent_policy_distribution()
        return np.linalg.norm(agent_dist - self.nash_equilibrium)


class RockPaperScissors(MatrixGameEnv):
    """
    Rock-Paper-Scissors game.

    Actions: 0=Rock, 1=Paper, 2=Scissors
    Nash equilibrium: (1/3, 1/3, 1/3)
    """

    def __init__(self, opponent_strategy: str = "uniform", max_steps: int = 100):
        # Payoff matrix: rows=agent, cols=opponent
        # Win=1, Draw=0, Lose=-1
        payoff_matrix = np.array([
            [0, -1, 1],   # Rock vs Rock/Paper/Scissors
            [1, 0, -1],   # Paper vs Rock/Paper/Scissors
            [-1, 1, 0],   # Scissors vs Rock/Paper/Scissors
        ], dtype=np.float32)

        super().__init__(payoff_matrix, opponent_strategy, max_steps)
        self.action_names = ["Rock", "Paper", "Scissors"]

    def _compute_nash_equilibrium(self) -> np.ndarray:
        return np.array([1/3, 1/3, 1/3])


class MatchingPennies(MatrixGameEnv):
    """
    Matching Pennies game.

    Actions: 0=Heads, 1=Tails
    Player 1 wins if both match, Player 2 wins if different.
    Nash equilibrium: (0.5, 0.5) for both players.
    """

    def __init__(self, opponent_strategy: str = "uniform", max_steps: int = 100):
        # Row player wants to match
        payoff_matrix = np.array([
            [1, -1],   # Heads vs Heads/Tails
            [-1, 1],   # Tails vs Heads/Tails
        ], dtype=np.float32)

        super().__init__(payoff_matrix, opponent_strategy, max_steps)
        self.action_names = ["Heads", "Tails"]

    def _compute_nash_equilibrium(self) -> np.ndarray:
        return np.array([0.5, 0.5])


class IteratedPrisonersDilemma(gym.Env):
    """
    Iterated Prisoner's Dilemma (IPD).

    Actions: 0=Cooperate, 1=Defect

    Payoff matrix:
                   Opponent
                   C    D
    Agent    C    3,3  0,5
             D    5,0  1,1

    Tests whether PPO can learn cooperative strategies like Tit-for-Tat.
    """

    def __init__(
        self,
        opponent_strategy: str = "tit_for_tat",
        max_steps: int = 200,
        memory_length: int = 5,
    ):
        """
        Args:
            opponent_strategy: Opponent's strategy
                - "always_cooperate": Always cooperate
                - "always_defect": Always defect
                - "tit_for_tat": Copy agent's last action
                - "random": Random actions
                - "grim_trigger": Cooperate until agent defects, then always defect
            max_steps: Maximum steps per episode
            memory_length: How many past actions to include in observation
        """
        super().__init__()

        self.opponent_strategy = opponent_strategy
        self.max_steps = max_steps
        self.memory_length = memory_length

        # Payoff matrix for agent (row player)
        self.payoff_matrix = np.array([
            [3, 0],  # Cooperate vs Cooperate/Defect
            [5, 1],  # Defect vs Cooperate/Defect
        ], dtype=np.float32)

        # Action space
        self.action_space = spaces.Discrete(2)
        self.action_names = ["Cooperate", "Defect"]

        # Observation: one-hot encoding of last N actions (agent, opponent)
        # Shape: (memory_length, 4) flattened -> (memory_length * 4,)
        obs_dim = memory_length * 4  # 4 = one-hot for 2 actions * 2 players
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_dim,), dtype=np.float32
        )

        # State
        self.step_count = 0
        self.agent_history = []
        self.opponent_history = []
        self.triggered = False  # For grim trigger

    def _get_opponent_action(self) -> int:
        if self.opponent_strategy == "always_cooperate":
            return 0
        elif self.opponent_strategy == "always_defect":
            return 1
        elif self.opponent_strategy == "random":
            return np.random.randint(2)
        elif self.opponent_strategy == "tit_for_tat":
            if not self.agent_history:
                return 0  # Start with cooperate
            return self.agent_history[-1]  # Mirror agent's last action
        elif self.opponent_strategy == "grim_trigger":
            if self.triggered:
                return 1
            return 0
        else:
            raise ValueError(f"Unknown opponent strategy: {self.opponent_strategy}")

    def _get_observation(self) -> np.ndarray:
        """Create observation from action history."""
        obs = np.zeros((self.memory_length, 4), dtype=np.float32)

        for i in range(min(len(self.agent_history), self.memory_length)):
            idx = len(self.agent_history) - 1 - i
            # Agent action one-hot
            obs[i, self.agent_history[idx]] = 1.0
            # Opponent action one-hot (offset by 2)
            obs[i, 2 + self.opponent_history[idx]] = 1.0

        return obs.flatten()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        self.step_count = 0
        self.agent_history = []
        self.opponent_history = []
        self.triggered = False

        return self._get_observation(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        # Get opponent action
        opponent_action = self._get_opponent_action()

        # Check grim trigger
        if self.opponent_strategy == "grim_trigger" and action == 1:
            self.triggered = True

        # Compute reward
        reward = self.payoff_matrix[action, opponent_action]

        # Update history
        self.agent_history.append(action)
        self.opponent_history.append(opponent_action)
        self.step_count += 1

        # Observation
        obs = self._get_observation()

        # Termination
        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "agent_action": action,
            "opponent_action": opponent_action,
            "payoff": reward,
            "mutual_cooperation": action == 0 and opponent_action == 0,
            "mutual_defection": action == 1 and opponent_action == 1,
        }

        return obs, reward, terminated, truncated, info

    def get_cooperation_rate(self) -> Dict[str, float]:
        """Get cooperation rates for both players."""
        if not self.agent_history:
            return {"agent": 0.0, "opponent": 0.0}

        agent_coop = self.agent_history.count(0) / len(self.agent_history)
        opponent_coop = self.opponent_history.count(0) / len(self.opponent_history)

        return {"agent": agent_coop, "opponent": opponent_coop}


def analyze_nash_convergence(
    agent,
    game_env: MatrixGameEnv,
    n_episodes: int = 100,
) -> Dict:
    """
    Analyze how well the agent's policy converges to Nash equilibrium.

    Args:
        agent: Trained PPO agent
        game_env: Matrix game environment
        n_episodes: Number of episodes to run

    Returns:
        Analysis results
    """
    action_counts = np.zeros(game_env.n_actions)
    total_reward = 0
    n_steps = 0

    for _ in range(n_episodes):
        obs, _ = game_env.reset()
        done = False

        while not done:
            obs_array = np.array([obs])
            action, _, _ = agent.predict(obs_array, deterministic=False)
            action = action[0]

            obs, reward, terminated, truncated, _ = game_env.step(action)
            done = terminated or truncated

            action_counts[action] += 1
            total_reward += reward
            n_steps += 1

    # Compute empirical distribution
    empirical_dist = action_counts / action_counts.sum()

    # Compare to Nash
    nash_dist = game_env.nash_equilibrium
    kl_divergence = np.sum(empirical_dist * np.log(empirical_dist / (nash_dist + 1e-10) + 1e-10))
    l2_distance = np.linalg.norm(empirical_dist - nash_dist)

    return {
        "empirical_distribution": empirical_dist.tolist(),
        "nash_equilibrium": nash_dist.tolist(),
        "kl_divergence": float(kl_divergence),
        "l2_distance": float(l2_distance),
        "mean_reward": total_reward / n_steps,
        "n_episodes": n_episodes,
        "n_steps": n_steps,
    }


# Register environments with Gymnasium
gym.register(
    id="RockPaperScissors-v0",
    entry_point="src.experiments.matrix_games:RockPaperScissors",
)

gym.register(
    id="MatchingPennies-v0",
    entry_point="src.experiments.matrix_games:MatchingPennies",
)

gym.register(
    id="IteratedPrisonersDilemma-v0",
    entry_point="src.experiments.matrix_games:IteratedPrisonersDilemma",
)


if __name__ == "__main__":
    # Test environments
    print("Testing Rock-Paper-Scissors...")
    env = RockPaperScissors()
    obs, _ = env.reset()
    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  Action: {env.action_names[action]}, Reward: {reward}")

    print(f"\nNash equilibrium: {env.nash_equilibrium}")
    print(f"Agent distribution: {env.get_agent_policy_distribution()}")

    print("\nTesting Iterated Prisoner's Dilemma...")
    env = IteratedPrisonersDilemma(opponent_strategy="tit_for_tat")
    obs, _ = env.reset()
    for _ in range(20):
        action = 0  # Always cooperate
        obs, reward, terminated, truncated, info = env.step(action)

    print(f"Cooperation rates: {env.get_cooperation_rate()}")
