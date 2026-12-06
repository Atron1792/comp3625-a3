import random

import matplotlib.pyplot as plt
import numpy as np

from agent import ACTIONS, GENOME_SIZE, N_FEATURES, feature_names, state_to_features
from gridworld import GridWorld


def _as_gen_pop_batch(arr: np.ndarray) -> np.ndarray:
    """
    Normalize (n_gen, pop, ...) or (n_seeds, n_gen, pop, ...) into
    (n_gen, batch, ...) so downstream summaries don't care about seed count.

    Decided by number of dimensions, not by comparing axis lengths: a single seed
    has 2 dims for per-individual values (fitness) and 3 for genomes; a stack has one more.
    """
    per_genome = arr.shape[-1] == GENOME_SIZE
    stacked = arr.ndim == (4 if per_genome else 3)
    if stacked:
        # (n_seeds, n_gen, pop, ...) -> (n_gen, n_seeds * pop, ...)
        arr = np.moveaxis(arr, 0, 1)
        return arr.reshape(arr.shape[0], -1, *arr.shape[3:])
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
    learned = _as_gen_pop_batch(log["learned"])[generations]
    genomes = _as_gen_pop_batch(log["genomes"])[generations]
    delta = learned - genomes
    return delta.mean(axis=(0, 1))


def genome_drift(log: dict, window: int = 5) -> np.ndarray:
    """
    Smoothed evolutionary drift relative to generation 0.
    Returns shape (n_gen, GENOME_SIZE).
    """
    pop_mean = _genome_mean_over_pop(log, "genomes")  # (n_gen, GENOME_SIZE)
    n_gen = pop_mean.shape[0]

    smoothed = np.empty_like(pop_mean)
    for g in range(n_gen):
        start = max(0, g - window + 1)
        smoothed[g] = pop_mean[start:g + 1].mean(axis=0)

    return smoothed - pop_mean[0]


def cosine_similarity_over_time(drift: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between each generation's drift vector and a fixed target vector.
    Returns shape (n_gen,), with NaN where norm is zero.
    """
    dots = drift @ target
    norms = np.linalg.norm(drift, axis=1) * np.linalg.norm(target)

    with np.errstate(divide="ignore", invalid="ignore"):
        sims = dots / norms

    return np.where(norms > 0, sims, np.nan)


def center_over_actions(vecs: np.ndarray) -> np.ndarray:
    """
    Subtract per-feature mean across actions so constant Q-shifts don't affect argmax.
    Preserves trailing shape (..., GENOME_SIZE).
    """
    shaped = vecs.reshape(*vecs.shape[:-1], len(ACTIONS), N_FEATURES)
    centered = shaped - shaped.mean(axis=-2, keepdims=True)
    return centered.reshape(vecs.shape)

# Behaviour-space tools
def sample_state_features(n_states: int = 5000, size: int = 7, seed: int = 12345) -> np.ndarray:
    """
    Sample feature vectors (n_states, N_FEATURES) from random open cells across
    freshly generated GridWorlds (one new world per 25 states) using isolated RNG state.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)

    try:
        features = []
        world = None
        open_cells = []

        for i in range(n_states):
            if i % 25 == 0:
                world = GridWorld(
                    size=size,
                    state_includes_location=False,
                    state_includes_sensory=True,
                    randomize_each_trial=False,
                )
                open_cells = [
                    (r, c)
                    for r in range(size)
                    for c in range(size)
                    if world.grid[r, c] != "wall"
                ]
            world.current_coords = random.choice(open_cells)
            features.append(state_to_features(world.get_current_state()))

        return np.asarray(features)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

def q_values(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute Q-values for genomes (..., GENOME_SIZE) across states X (n_states, N_FEATURES)."""
    weights = genomes.reshape(*genomes.shape[:-1], len(ACTIONS), N_FEATURES)
    return np.einsum("...af,sf->...sa", weights, X)


def greedy_actions(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Greedy action index per genome and state: shape (..., n_states)."""
    return q_values(genomes, X).argmax(axis=-1)


def null_band(similarity_fn, target: np.ndarray, n: int = 2000, seed: int = 0, q: float = 95) -> float:
    """Empirical q-th percentile of |similarity_fn(random_dirs, target)| under isotropic noise."""
    rng = np.random.default_rng(seed)
    random_dirs = rng.standard_normal((n, GENOME_SIZE))
    return float(np.percentile(np.abs(similarity_fn(random_dirs, target)), q))


def policy_agreement_over_time(log: dict, reference_actions: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Fraction of states where each individual's innate greedy action matches reference_actions.
    Returns shape (n_gen, batch).
    """
    innate_genomes = _as_gen_pop_batch(log["genomes"])  # (n_gen, batch, GENOME_SIZE)
    innate_acts = greedy_actions(innate_genomes, X)    # (n_gen, batch, n_states)
    return (innate_acts == reference_actions).mean(axis=-1)


def consensus_actions(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Majority-vote greedy action per state across a set of genomes (n, GENOME_SIZE)."""
    acts = greedy_actions(genomes, X)  # (n, n_states)
    votes = np.stack([(acts == a).sum(axis=0) for a in range(len(ACTIONS))], axis=-1)
    return votes.argmax(axis=-1)


def median_with_iqr(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (median, q25, q75) per generation from shape (n_gen, batch)."""
    batch_values = _as_gen_pop_batch(values)
    q25, median, q75 = np.percentile(batch_values, [25, 50, 75], axis=1)
    return median, q25, q75

# Figures
def _plot_iqr_band(ax, values: np.ndarray, label: str, color: str) -> None:
    med, lo, hi = median_with_iqr(values)
    gens = np.arange(1, len(med) + 1)
    ax.plot(gens, med, label=label, color=color)
    ax.fill_between(gens, lo, hi, color=color, alpha=0.2)


def plot_fitness(log_learn: dict, log_ga_only: dict):
    """Fig 1: lifetime and innate fitness across generations (median + IQR)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_iqr_band(ax, log_learn["fitness"], "GA + learning (lifetime)", "tab:blue")
    _plot_iqr_band(ax, log_learn["innate_fitness"], "GA + learning (innate, alpha=0)", "tab:cyan")
    _plot_iqr_band(ax, log_ga_only["fitness"], "GA only", "tab:orange")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Total reward per lifetime")
    ax.set_title("Fitness Over Generations")
    ax.legend()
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


def plot_weight_traces(log_learn: dict, log_ga_only: dict, picks: list[tuple[str, str]], early_gens: slice = slice(0, 5)):
    """Fig 3: mean innate weights for selected (action, feature) pairs vs. early learned delta."""
    names = feature_names()
    target = mean_learned_delta(log_learn, early_gens)
    mean_learn = _genome_mean_over_pop(log_learn, "genomes")
    mean_ga = _genome_mean_over_pop(log_ga_only, "genomes")
    gens = np.arange(1, mean_learn.shape[0] + 1)

    fig, axes = plt.subplots(1, len(picks), figsize=(4.5 * len(picks), 4), squeeze=False)
    for ax, (action, feat) in zip(axes[0], picks):
        idx = ACTIONS.index(action) * N_FEATURES + names.index(feat)
        ax.plot(gens, mean_learn[:, idx], label="GA + learning", color="tab:blue")
        ax.plot(gens, mean_ga[:, idx], label="GA only", color="tab:orange")
        ax.axhline(target[idx], color="k", ls="--", label="Early learned delta")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"{action}: {feat}")
        ax.set_xlabel("Generation")

    axes[0, 0].set_ylabel("Mean genome weight")
    axes[0, 0].legend()
    fig.tight_layout()
    return fig