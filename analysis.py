import random

import matplotlib.pyplot as plt
import numpy as np

from agent import ACTIONS, GENOME_SIZE, N_FEATURES, state_to_features
from gridworld import GridWorld


def _as_gen_pop_batch(arr: np.ndarray) -> np.ndarray:
    """
    Normalize (n_gen, pop, ...) or (n_seeds, n_gen, pop, ...) into
    (n_gen, batch, ...) so downstream summaries don't care about seed count.

    Decided by number of dimensions, not by comparing axis lengths: a single seed
    has 2 dims for per-individual values (fitness) and 3 for genomes; a stack has one more.
    """
    per_genome = arr.shape[-1] == GENOME_SIZE # Check if we are working with genomes  or fitness arrays
    stacked = arr.ndim == (4 if per_genome else 3) # 4 dimensions with using seeds for genomes
    if stacked:
        # (n_seeds, n_gen, pop, ...) -> (n_gen, n_seeds * pop, ...)
        arr = np.moveaxis(arr, 0, 1)  # seed axis after generation axis: (n_gen, n_seeds, pop, ...)
        return arr.reshape(arr.shape[0], -1, *arr.shape[3:])  # merge seeds and population
    return arr

def _genome_mean_over_pop(log: dict, key: str = "genomes") -> np.ndarray:
    """Return mean genome per generation: shape (n_gen, GENOME_SIZE)."""
    batch = _as_gen_pop_batch(log[key])  # (n_gen, batch, GENOME_SIZE)
    return batch.mean(axis=1)

# Weight-space summaries
def mean_learned_delta(log: dict, generations: slice) -> np.ndarray:
    """
    Mean weight change (learned - genome) across selected generations and individuals.
    Returns shape (GENOME_SIZE,).
    """
    learned = _as_gen_pop_batch(log["learned"])[generations] # Retrieve learned genomes
    genomes = _as_gen_pop_batch(log["genomes"])[generations] # Retrieves starting genomes
    delta = learned - genomes # Calculate the learned weight
    return delta.mean(axis=(0, 1)) # Return the mean


def genome_drift(log: dict, window: int = 5) -> np.ndarray:
    """
    Smoothed evolutionary drift relative to generation 0.
    Returns shape (n_gen, GENOME_SIZE).
    """
    pop_mean = _genome_mean_over_pop(log, "genomes")  # (n_gen, GENOME_SIZE)
    n_gen = pop_mean.shape[0] # Number of generations

    smoothed = np.empty_like(pop_mean) # Creates empty array with same data type as pop_mean
    for g in range(n_gen): # For each generation
        start = max(0, g - window + 1) # calculate first generation in the window
        smoothed[g] = pop_mean[start:g + 1].mean(axis=0) # # Calculate the average over the window

    return smoothed - pop_mean[0] # From smooth genome, subtract the start mean genome


def cosine_similarity_over_time(drift: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between each generation's drift vector and a fixed target vector.
    Returns shape (n_gen,), with NaN where norm is zero.
    """
    dots = drift @ target # Matrx multiplication for dot producsts
    norms = np.linalg.norm(drift, axis=1) * np.linalg.norm(target) # Euclidean length of vector

    with np.errstate(divide="ignore", invalid="ignore"):
        sims = dots / norms # Calculate the similarity for generation

    return np.where(norms > 0, sims, np.nan) # Return when the similarity is positive or else nan


def center_over_actions(vecs: np.ndarray) -> np.ndarray:
    """
    Subtract per-feature mean across actions so constant Q-shifts don't affect argmax.
    Preserves trailing shape (..., GENOME_SIZE).
    """
    shaped = vecs.reshape(*vecs.shape[:-1], len(ACTIONS), N_FEATURES) # Reshape to action specific weight vector
    centered = shaped - shaped.mean(axis=-2, keepdims=True) # average weight across these vectors
    return centered.reshape(vecs.shape) # Back to original format

# Behaviour-space tools
def sample_state_features(n_states: int = 5000, size: int = 7, seed: int = 12345) -> np.ndarray:
    """
    Sample feature vectors (n_states, N_FEATURES) from random open cells across
    freshly generated GridWorlds (one new world per 25 states) using isolated RNG state.
    """
    # Use two randoms, one for reproducibility, the other for random processes
    py_state = random.getstate()
    np_state = np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)

    try:
        features = []
        world = None
        open_cells = []

        for i in range(n_states):
            if i % 25 == 0: # New world creates every 25 samples
                world = GridWorld(
                    size=size,
                    state_includes_location=False,
                    state_includes_sensory=True,
                    randomize_each_trial=False,
                )
                # Find open cells
                open_cells = [
                    (r, c)
                    for r in range(size)
                    for c in range(size)
                    if world.grid[r, c] != "wall"
                ]
            # select random open cell, assign as agents current position
            world.current_coords = random.choice(open_cells)
            # Get current state and convert to features to add to sample
            features.append(state_to_features(world.get_current_state()))

        return np.asarray(features) # return all sampled states
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

def q_values(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute Q-values for genomes (..., GENOME_SIZE) across states X (n_states, N_FEATURES)."""
    weights = genomes.reshape(*genomes.shape[:-1], len(ACTIONS), N_FEATURES) # Reshape flat values to action specific weight matrices
    return np.einsum("...af,sf->...sa", weights, X) # Calculate all dot products in one operation


def greedy_actions(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Greedy action index per genome and state: shape (..., n_states)."""
    # Each value will be each individuals preferred action for one samples state
    return q_values(genomes, X).argmax(axis=-1) # Return index of highest Q-value of last dimension


def null_band(similarity_fn, target: np.ndarray, n: int = 2000, seed: int = 0, q: float = 95) -> float:
    """Empirical q-th percentile of |similarity_fn(random_dirs, target)| under isotropic noise."""
    rng = np.random.default_rng(seed) # Random rng
    random_dirs = rng.standard_normal((n, GENOME_SIZE)) # Random vectors for our random reference directions
    # 95th percentile. Meaning if 95% of absoulte cosine similarities fall arounf 0.15, 0.45 would be a strong alignment
    return float(np.percentile(np.abs(similarity_fn(random_dirs, target)), q)) # Calculate the similarity in the absolute value


def policy_agreement_over_time(log: dict, reference_actions: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Fraction of states where each individual's innate greedy action matches reference_actions.
    Returns shape (n_gen, batch).
    """
    innate_genomes = _as_gen_pop_batch(log["genomes"])  # (n_gen, batch, GENOME_SIZE)
    innate_acts = greedy_actions(innate_genomes, X)    # (n_gen, batch, n_states)
    return (innate_acts == reference_actions).mean(axis=-1) # calculate the agreement


def consensus_actions(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Majority-vote greedy action per state across a set of genomes (n, GENOME_SIZE)."""
    acts = greedy_actions(genomes, X)  # (n, n_states)
    num_actions = len(ACTIONS)
    votes = np.stack([(acts == action_idx).sum(axis=0) for action_idx in range(num_actions)], axis=-1)  # (n_states, n_actions)
    return votes.argmax(axis=-1)  # winning action per state: (n_states,)

def median_with_iqr(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (median, q25, q75) per generation from shape (n_gen, batch)."""
    batch_values = _as_gen_pop_batch(values)
    q25, median, q75 = np.percentile(batch_values, [25, 50, 75], axis=1)
    return median, q25, q75

# Figures
def _plot_iqr_band(ax, values: np.ndarray, label: str, color: str,
                   ls: str = "-", band_alpha: float = 0.2) -> None:
    med, lo, hi = median_with_iqr(values)
    gens = np.arange(1, len(med) + 1)
    ax.plot(gens, med, label=label, color=color, ls=ls, lw=2)
    ax.fill_between(gens, lo, hi, color=color, alpha=band_alpha)


def plot_fitness(log_learn: dict, log_ga_only: dict):
    """Fig 1: lifetime and innate fitness across generations (median + IQR)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_iqr_band(ax, log_learn["fitness"], "GA + learning (lifetime)", "tab:blue")
    # Same genomes evaluated with learning switched off: what evolution alone has built in.
    # The gap between this line and the lifetime line is what learning adds within a lifetime.
    _plot_iqr_band(ax, log_learn["innate_fitness"], "GA + learning (innate: learning switched off)",
                   "tab:green", ls="--", band_alpha=0.1)
    _plot_iqr_band(ax, log_ga_only["fitness"], "GA only", "tab:orange")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Total reward per lifetime")
    ax.set_title("Fitness Over Generations")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig

def plot_assimilation(log_learn: dict, log_ga_only: dict, early_gens: slice = slice(0, 5)):
    """Fig 2: cosine similarity between action-centred genome drift and early learned delta."""
    target = mean_learned_delta(log_learn, early_gens)

    def centred_cos(drift_vecs: np.ndarray, target_vec: np.ndarray) -> np.ndarray:
        return cosine_similarity_over_time(
            center_over_actions(drift_vecs),
            center_over_actions(target_vec))

    band = null_band(centred_cos, target)

    fig, ax = plt.subplots(figsize=(8, 5))
    for log, label, color in [
        (log_learn, "GA + learning", "tab:blue"),
        (log_ga_only, "GA only", "tab:orange"),
    ]:
        sim = centred_cos(genome_drift(log), target)
        ax.plot(np.arange(1, len(sim) + 1), sim, label=label, color=color)

    ax.axhspan(-band, band, color="grey", alpha=0.2, label=f"Chance (|cos| < {band:.2f})")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("Generation")
    ax.set_ylabel(f"Cosine similarity (gens {early_gens.start}-{early_gens.stop - 1} target)")
    ax.set_title("Weight-Space Assimilation")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_policy_agreement(log_learn: dict, log_ga_only: dict, early_gens: slice = slice(0, 5), X: np.ndarray | None = None):
    """Fig 2b: agreement between innate greedy policy and early end-of-life consensus policy."""
    if X is None:
        X = sample_state_features()

    early_learned = _as_gen_pop_batch(log_learn["learned"])[early_gens].reshape(-1, GENOME_SIZE)
    reference = consensus_actions(early_learned, X)

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_iqr_band(ax, policy_agreement_over_time(log_learn, reference, X), "GA + learning (innate)", "tab:blue")
    _plot_iqr_band(ax, policy_agreement_over_time(log_ga_only, reference, X), "GA only", "tab:orange")

    ax.axhline(1 / len(ACTIONS), color="grey", ls="--", label="Chance (0.25)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Policy agreement")
    ax.set_ylim(0, 1)
    ax.set_title("Behavioural Assimilation")
    ax.legend()
    fig.tight_layout()
    return fig
