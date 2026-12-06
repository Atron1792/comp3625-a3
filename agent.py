"""
The only change from Derek's lab: the starting weights are handed in instead of being hard-coded, 
and learning can be switched off (alpha=0)
so we can measure innate, pre-learning performance.
"""

import random

import numpy as np

from gridworld import GridWorld

ACTIONS = ["up", "right", "down", "left"]
N_FEATURES = 13 # 12 sensory inputs + 1 bias
GENOME_SIZE = len(ACTIONS) * N_FEATURES

GAMMA = 0.9

def state_to_features(state: dict) -> np.ndarray:
    """Convert the sensory dict into a feature vector. Index 0 is a constant bias term of 1."""
    keys = sorted(state.keys())  # sorted so the features are always in the same order
    values = [float(state[k]) for k in keys] # iterate through each key in sorted list and get value
    return np.array([1.0] + values) # creates list containing bias plus all values

def predict_q_values(weights: dict, features: np.ndarray, actions: list) -> dict:
    """Q(s, a) for every action: the dot product of that action's weights and the features."""
    # Iterate through actions and get weight associated with that action
    # Calculate dot products between actions and current feature vector
    # Convert each weight to a regular float
    return {a: float(np.dot(weights[a], features)) for a in actions} 

def choose_action(q_vals: dict, actions: list, epsilon: float) -> str:
    """Epsilon-greedy: explore with probability epsilon, otherwise pick the best action."""
    if random.random() < epsilon:
        return random.choice(actions)
    best_q = max(q_vals.values()) # Get the best q value
    best_actions = [a for a in actions if q_vals[a] == best_q]
    return random.choice(best_actions)  # break ties randomly


def feature_names() -> list:
    """
    Names for the 13 feature columns, in the same order as state_to_features.
    """
    sensory_features = [
        "wall_up", "wall_right", "wall_down", "wall_left",
        "hazard_up", "hazard_right", "hazard_down", "hazard_left",
        "goal_up", "goal_right", "goal_down", "goal_left"
    ]

    return ["bias"] + sorted(sensory_features)

def genome_to_weights(genome: np.ndarray) -> dict:
    """Reshape a flat genome (GENOME_SIZE,) into {action: weight vector (N_FEATURES,)}."""
    # For index and action, extract the weights associated with that action
    return {action: genome[index * N_FEATURES:(index + 1) * N_FEATURES].copy()
            for index, action in enumerate(ACTIONS)}

def weights_to_genome(weights: dict) -> np.ndarray:
    """Inverse of genome_to_weights: flatten {action: vector} into one array in ACTIONS order."""
    # For each action, get the weight and concatentate for contigious genome 
    return np.concatenate([weights[a] for a in ACTIONS])

def live(world: GridWorld, genome: np.ndarray, n_steps: int, alpha: float, epsilon: float):
    """
    Live one lifetime in the world, starting from the genome's weights.

    The genome itself is not modified (learning happens on a copy). Copy holds what is learnt

    :param alpha: learning rate. alpha=0 means no learning (innate behaviour only).
    :param epsilon: exploration rate (keep it simple: fixed value, no schedule)
    :return: (final_weights as a flat array, total_reward over the lifetime)
    """
    weights = genome_to_weights(genome) # Get the weights
    x = state_to_features(world.reset()) # Reset sensory state and convert that dictionary into the features
    total_reward = 0.0 # Initial reward

    for _ in range(n_steps):
        # Act
        q_vals = predict_q_values(weights, x, ACTIONS) # Get the q values
        a = choose_action(q_vals, ACTIONS, epsilon)  # Choose best action
        next_state, reward = world.step(a) # Execute the action and get the reward
        x_next = state_to_features(next_state) # gets the next state as features

        # Target
        if reward == 1:
            target = reward
        else:
            next_q = predict_q_values(weights, x_next, ACTIONS)
            target = reward + GAMMA * max(next_q.values())

        # nudge this action's weights toward the target
        weights[a] += alpha * (target - q_vals[a]) * x

        total_reward += reward
        x = x_next

    return weights_to_genome(weights), total_reward
