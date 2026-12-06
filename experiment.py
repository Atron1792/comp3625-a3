import random

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import numpy as np

import analysis
from ga import ALPHA, evolve


def save_logs(out_path: str, log_learn: dict, log_ga_only: dict):
    np.savez_compressed(out_path,
                        **{f"learn_{k}": v for k, v in log_learn.items()},
                        **{f"ga_only_{k}": v for k, v in log_ga_only.items()})


def load_logs(path: str):
    """Inverse of save_logs: returns (log_learn, log_ga_only)."""
    data = np.load(path)
    log_learn = {k[len("learn_"):]: data[k] for k in data.files if k.startswith("learn_")}
    log_ga_only = {k[len("ga_only_"):]: data[k] for k in data.files if k.startswith("ga_only_")}
    return log_learn, log_ga_only


def make_figures(log_learn: dict, log_ga_only: dict, prefix: str = ""):
    X = analysis.sample_state_features()
    figs = {
        "fig1_fitness": analysis.plot_fitness(log_learn, log_ga_only),
        "fig2_assimilation": analysis.plot_assimilation(log_learn, log_ga_only),
        "fig2b_policy_agreement": analysis.plot_policy_agreement(log_learn, log_ga_only, X=X),
        "fig3_weight_traces": analysis.plot_weight_traces(
            log_learn, log_ga_only,
            picks=[("right", "hazard_right"), ("down", "goal_down"), ("right", "bias")]),
    }
    for name, fig in figs.items():
        fig.savefig(f"{prefix}{name}.png", dpi=150)
    return figs


def main(seed: int = 0, out_path: str = "logs.npz"):
    """
    1. Seed random / numpy.
    2. log_learn = evolve(alpha=ALPHA)  # GA + learning
    3. log_ga_only = evolve(alpha=0.0)  # control: GA alone
    4. Save both logs to out_path (so plots can be redone without rerunning).
    5. Call the three plot functions in analysis.py.
    (Later, if time allows: repeat over several seeds and report mean +/- std.)
    """
    random.seed(seed)        # gridworld generation, epsilon-greedy
    np.random.seed(seed)     # genomes, selection, crossover, mutation
    log_learn = evolve(alpha=ALPHA)

    # reseed so the control starts from the same generation-0 population
    random.seed(seed)
    np.random.seed(seed)
    log_ga_only = evolve(alpha=0.0)

    save_logs(out_path, log_learn, log_ga_only)
    make_figures(log_learn, log_ga_only)


if __name__ == "__main__":
    main()
    