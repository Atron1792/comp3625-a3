import matplotlib.pyplot as plt
import numpy as np

from agent import ACTIONS, GENOME_SIZE, N_FEATURES, feature_names


def mean_learned_delta(log: dict, generations: slice) -> np.ndarray:
    """
    What learning added: mean of (learned - genome) over the given generations
    and all individuals. Shape (GENOME_SIZE,).
    (Subtract the starting genome since the raw end-of-life weights are mostly the random
    starting genome, which will hide what was learned.)
    """
    pass

def genome_drift(log: dict, window: int = 5) -> np.ndarray:
    """
    What evolution has built in: for each generation g, the mean genome over the
    last window of generations (up to g) minus the mean genome of generation 0.
    Shape (n_gen, GENOME_SIZE). The window smooths generation-to-generation noise.
    """
    pass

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

def median_with_iqr(values: np.ndarray):
    """
    Collapse a (n_gen, pop) array to per-generation summaries.
    :return: (median, q25, q75), each shape (n_gen,)
    """
    pass

def plot_fitness(log_learn: dict, log_ga_only: dict):
    """
    Fig 1: median with iqr fitness per generation for
        - GA+learning (lifetime fitness)
        - GA-only
        - the innate no-learning fitness of the GA+learning population
    Shows GA+learning ahead of GA-only, and innate performance rising over generations.
    """
    pass


def plot_assimilation(log_learn: dict, log_ga_only: dict, early_gens: slice = slice(0, 5)):
    """
    Fig 2: cosine similarity between genome drift and the early learned delta,
    over generations, for both conditions.
        target = mean_learned_delta(log_learn, early_gens)   # same target for both lines
    Draw the chance band, about +/- 1/sqrt(GENOME_SIZE)
    Reading it: a line rising above the band means the genome is moving toward what
    was learned early. GA-only is the comparison.
    """
    pass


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
    pass