import random

import matplotlib.pyplot as plt
import numpy as np

from agent import ACTIONS, GENOME_SIZE, N_FEATURES, feature_names, state_to_features
from gridworld import GridWorld

# Weight-space summaries
def mean_learned_delta(log: dict, generations: slice) -> np.ndarray:
    """
    What learning added: mean of (learned - genome) over the given generations
    and all individuals. Shape (GENOME_SIZE,).
    (Subtract the starting genome since the raw end-of-life weights are mostly the random
    starting genome, which will hide what was learned.)
    """
    delta = log['learned'][generations] - log['genomes'][generations]  # (g, pop, GENOME_SIZE)
    return delta.mean(axis=(0, 1))


def genome_drift(log: dict, window: int = 5) -> np.ndarray:
    """
    What evolution has built in: for each generation g, the mean genome over the
    last window of generations (up to g) minus the mean genome of generation 0.
    Shape (n_gen, GENOME_SIZE). The window smooths generation-to-generation noise.
    """
    pop_mean = log['genomes'].mean(axis=1)  # (n_gen, GENOME_SIZE)
    n_gen = pop_mean.shape[0]

    smoothed = np.empty_like(pop_mean)
    for g in range(n_gen):
        start = max(0, g - window + 1)
        smoothed[g] = pop_mean[start:g + 1].mean(axis=0)

    return smoothed - pop_mean[0]


def cosine_similarity_over_time(drift: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between each generation's drift and one fixed target vector.
    drift: (n_gen, GENOME_SIZE), target: (GENOME_SIZE,). Returns (n_gen,), nan where a vector has zero length.
    """
    dots = drift @ target  # genome_drift() computes drift and passes into here
    norms = np.linalg.norm(drift, axis=1) * np.linalg.norm(target) # Normalize

    with np.errstate(divide="ignore", invalid="ignore"):
        similarities = dots / norms

    return np.where(norms > 0, similarities, np.nan)


def center_over_actions(vecs: np.ndarray) -> np.ndarray:
    """
    Remove the part of a weight vector that no greedy policy can see.

    Adding the same vector to every action's weights shifts all four Q-values
    equally, so argmax never changes. Subtract, for each feature, the mean
    over the four actions. Works on any array whose last axis is GENOME_SIZE.
    """
    shaped = vecs.reshape(*vecs.shape[:-1], len(ACTIONS), N_FEATURES)
    centered = shaped - shaped.mean(axis=-2, keepdims=True)
    return centered.reshape(vecs.shape)

# Behaviour-space tools
def sample_state_features(n_states: int = 5000, size: int = 15, seed: int = 12345) -> np.ndarray:
    """
    Feature vectors (n_states, N_FEATURES) for agents placed on random
    non-wall cells of freshly generated worlds (one new world per 25 states).
    Uses its own RNG state so it never disturbs the experiment's random streams.
    """
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        X = []
        world = None
        for i in range(n_states):
            if i % 25 == 0:
                world = GridWorld(size=size, state_includes_location=False,
                                  state_includes_sensory=True, randomize_each_trial=False)
                open_cells = [(r, c) for r in range(size) for c in range(size)
                              if world.grid[r, c] != 'wall']
            world.current_coords = random.choice(open_cells)
            X.append(state_to_features(world.get_current_state()))
        return np.array(X)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

def q_values(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Q-values for every genome on every state.
    genomes: (..., GENOME_SIZE), X: (n_states, N_FEATURES) -> (..., n_states, n_actions)
    """
    W = genomes.reshape(*genomes.shape[:-1], len(ACTIONS), N_FEATURES)
    return np.einsum('...af,sf->...sa', W, X)

def greedy_actions(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Greedy action index for each genome on each state: (..., n_states)."""
    return q_values(genomes, X).argmax(axis=-1)

def null_band(similarity_fn, target: np.ndarray, n: int = 2000, seed: int = 0, q: float = 95):
    """
    Empirical chance band: |similarity| that random isotropic directions reach
    q% of the time. Use this instead of 1/sqrt(GENOME_SIZE) for any metric that
    is not a plain cosine in all 52 dimensions.
    """
    rng = np.random.default_rng(seed)
    random_dirs = rng.standard_normal((n, GENOME_SIZE))
    return np.percentile(np.abs(similarity_fn(random_dirs, target)), q)

def policy_agreement_over_time(log: dict, reference_actions: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    For each generation, fraction of (individual, state) pairs where the
    individual's INNATE greedy action matches reference_actions.
    reference_actions: (n_states,) action indices. Returns (n_gen, pop).
    """
    innate = greedy_actions(log['genomes'], X)  # (n_gen, pop, n_states)
    return (innate == reference_actions).mean(axis=-1)

def consensus_actions(genomes: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Majority-vote greedy action per state over a set of genomes (n, GENOME_SIZE).
    Per-individual vote is used instead of argmax of the mean weights,
    because averaging weights then taking argmax is not the same as what any one agent does.
    """
    acts = greedy_actions(genomes, X)  # (n, n_states)
    counts = np.stack([(acts == a).sum(axis=0) for a in range(len(ACTIONS))], axis=-1)
    return counts.argmax(axis=-1)

def median_with_iqr(values: np.ndarray):
    """
    Collapse a (n_gen, pop) array to per-generation summaries.
    :return: (median, q25, q75), each shape (n_gen,)
    """
    q25, median, q75 = np.percentile(values, [25, 50, 75], axis=1)
    return median, q25, q75

# Figures
def _band(ax, values, label, color):
    med, lo, hi = median_with_iqr(values)
    gens = np.arange(1, len(med) + 1)
    ax.plot(gens, med, label=label, color=color)
    ax.fill_between(gens, lo, hi, color=color, alpha=0.2)


def plot_fitness(log_learn: dict, log_ga_only: dict):
    """
    Fig 1: median with iqr fitness per generation for
        - GA+learning (lifetime fitness)
        - GA-only
        - the innate no-learning fitness of the GA+learning population
    Shows GA+learning ahead of GA-only, and innate performance rising over generations.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    _band(ax, log_learn['fitness'], 'GA + learning (lifetime)', 'tab:blue')
    _band(ax, log_learn['innate_fitness'], 'GA + learning (innate, alpha=0)', 'tab:cyan')
    _band(ax, log_ga_only['fitness'], 'GA only', 'tab:orange')
    ax.set_xlabel('generation')
    ax.set_ylabel('total reward per lifetime')
    ax.set_title('Fitness (median, shaded = IQR)')
    ax.legend()
    fig.tight_layout()
    return fig

def plot_assimilation(log_learn: dict, log_ga_only: dict, early_gens: slice = slice(0, 5)):
    """
    Fig 2 (supplementary): cosine similarity between genome drift and the early learned
    delta, over generations, for both conditions, after centring over actions.
        target = mean_learned_delta(log_learn, early_gens)   # same target for both lines
    Centring removes the 13 directions that shift all four Q-values equally and so can
    never change behaviour. The chance band is empirical (random directions, same centring).
    Reading it: a line rising above the band means the genome is moving toward what
    was learned early. GA-only is the comparison.
    """
    target = mean_learned_delta(log_learn, early_gens)

    def centred_cos(d, t):
        return cosine_similarity_over_time(center_over_actions(d), center_over_actions(t))

    band = null_band(centred_cos, target)

    fig, ax = plt.subplots(figsize=(8, 5))
    for log, label, color in [(log_learn, 'GA + learning', 'tab:blue'),
                              (log_ga_only, 'GA only', 'tab:orange')]:
        sim = centred_cos(genome_drift(log), target)
        ax.plot(np.arange(1, len(sim) + 1), sim, label=label, color=color)
    ax.axhspan(-band, band, color='grey', alpha=0.2, label=f'chance (|cos| < {band:.2f})')
    ax.axhline(0, color='grey', lw=0.5)
    ax.set_xlabel('generation')
    ax.set_ylabel('cosine(genome drift, early learned delta)')
    ax.set_title(f'Weight-space assimilation (action-centred; target = learned delta, '
                 f'gens {early_gens.start}-{early_gens.stop - 1})')
    ax.legend()
    fig.tight_layout()
    return fig

def plot_policy_agreement(log_learn: dict, log_ga_only: dict, early_gens: slice = slice(0, 5),
                          X: np.ndarray | None = None):
    """
    Fig 2b: behavioural version of Fig 2. On a fixed bank of sensory states, how often
    does each generation's innate greedy action match what early learners did at end of life?
    Reference = majority-vote greedy action of early GA+learning learned weights.
    """
    if X is None:
        X = sample_state_features()
    early_learned = log_learn['learned'][early_gens].reshape(-1, GENOME_SIZE)
    reference = consensus_actions(early_learned, X)

    fig, ax = plt.subplots(figsize=(8, 5))
    _band(ax, policy_agreement_over_time(log_learn, reference, X), 'GA + learning (innate)', 'tab:blue')
    _band(ax, policy_agreement_over_time(log_ga_only, reference, X), 'GA only', 'tab:orange')
    ax.axhline(1 / len(ACTIONS), color='grey', ls='--', label='chance (1/4)')
    ax.set_xlabel('generation')
    ax.set_ylabel('fraction of states: innate action = early learned action')
    ax.set_ylim(0, 1)
    ax.set_title('Behavioural assimilation (median, shaded = IQR)')
    ax.legend()
    fig.tight_layout()
    return fig

def plot_weight_traces(log_learn: dict, log_ga_only: dict, picks: list,
                       early_gens: slice = slice(0, 5)):
    """
    Fig 3: for a few hand-picked weights, mean genome value over generations, for both
    conditions, with a reference line at the value learned during life in the early
    generations (the early learned delta for that weight).
    Example picks: ('right', 'hazard_right'), ('down', 'goal_down'), ('right', 'bias').

    :param picks: list of (action, feature_name) tuples; index into the genome with
                  ACTIONS.index(action) * N_FEATURES + feature_names().index(name)
    """
    names = feature_names()
    target = mean_learned_delta(log_learn, early_gens)
    mean_learn = log_learn['genomes'].mean(axis=1)
    mean_ga = log_ga_only['genomes'].mean(axis=1)
    gens = np.arange(1, mean_learn.shape[0] + 1)

    fig, axes = plt.subplots(1, len(picks), figsize=(4.5 * len(picks), 4), squeeze=False)
    for ax, (action, feat) in zip(axes[0], picks):
        idx = ACTIONS.index(action) * N_FEATURES + names.index(feat)
        ax.plot(gens, mean_learn[:, idx], label='GA + learning', color='tab:blue')
        ax.plot(gens, mean_ga[:, idx], label='GA only', color='tab:orange')
        ax.axhline(target[idx], color='k', ls='--', label='early learned delta')
        ax.axhline(0, color='grey', lw=0.5)
        ax.set_title(f'Q({action}) weight on {feat}')
        ax.set_xlabel('generation')
    axes[0, 0].set_ylabel('mean genome value')
    axes[0, 0].legend()
    fig.tight_layout()
    return fig