from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")  # render figures without a display
import numpy as np

import analysis
from ga import ALPHA, evolve


def seed_everything(seed: int) -> None:
    """Seed Python and NumPy RNGs so runs start identically."""
    random.seed(seed)
    np.random.seed(seed)


def save_logs(out_path: str | Path, log_learn: dict, log_ga_only: dict) -> None:
    """Save paired GA+learning and GA-only logs into a single compressed archive."""
    np.savez_compressed(
        out_path,
        **{f"learn_{k}": v for k, v in log_learn.items()},
        **{f"ga_only_{k}": v for k, v in log_ga_only.items()},
    )


def load_logs(path: str | Path) -> tuple[dict, dict]:
    """Load (log_learn, log_ga_only) from an archive created by save_logs."""
    with np.load(path) as data:
        log_learn = {k[len("learn_"):]: data[k] for k in data.files if k.startswith("learn_")}
        log_ga_only = {k[len("ga_only_"):]: data[k] for k in data.files if k.startswith("ga_only_")}
    return log_learn, log_ga_only


def run_single_seed(seed: int, out_path: str | Path | None = None) -> tuple[dict, dict]:
    """Run one paired seed (GA + learning vs. GA only) and optionally save logs."""
    seed_everything(seed)
    log_learn = evolve(alpha=ALPHA)

    # Reseed so GA-only starts from the exact same generation-0 population.
    seed_everything(seed)
    log_ga_only = evolve(alpha=0.0)

    if out_path is not None:
        save_logs(out_path, log_learn, log_ga_only)

    return log_learn, log_ga_only


def stack_logs(seed_logs: list[dict]) -> dict:
    """
    Combine per-seed logs into a single dict with a leading seed axis:
    array shape becomes (n_seeds, n_gen, pop, ...).
    """
    keys = seed_logs[0].keys()
    return {k: np.stack([entry[k] for entry in seed_logs], axis=0) for k in keys}


def run_multi_seed(seeds: list[int] | range = range(5), out_dir: str | Path = "runs") -> tuple[dict, dict]:
    """Run paired experiments across multiple seeds, save each seed, and return stacked logs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    learn_runs = []
    ga_only_runs = []

    for seed in seeds:
        print(f"\nSeed {seed}")
        log_learn, log_ga_only = run_single_seed(seed, out_path=out_dir / f"seed_{seed}.npz")
        learn_runs.append(log_learn)
        ga_only_runs.append(log_ga_only)

    return stack_logs(learn_runs), stack_logs(ga_only_runs)


def make_figures(log_learn: dict, log_ga_only: dict, out_dir: str | Path = ".", prefix: str = "") -> dict:
    """Generate and save all four summary figures."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state_features = analysis.sample_state_features()
    figs = {
        "fig1_fitness": analysis.plot_fitness(log_learn, log_ga_only),
        "fig2_assimilation": analysis.plot_assimilation(log_learn, log_ga_only),
        "fig2b_policy_agreement": analysis.plot_policy_agreement(log_learn, log_ga_only, X=state_features),
        "fig3_weight_traces": analysis.plot_weight_traces(
            log_learn,
            log_ga_only,
            picks=[("right", "hazard_right"), ("down", "goal_down"), ("right", "bias")],
        ),
    }

    for name, fig in figs.items():
        fig.savefig(out_dir / f"{prefix}{name}.png", dpi=150)

    return figs


def main(seeds: list[int] | range = range(5), out_dir: str | Path = "runs") -> None:
    """Run multi-seed experiment (use seeds=[0] for a single-seed quick test)."""
    stacked_learn, stacked_ga_only = run_multi_seed(seeds=seeds, out_dir=out_dir)
    make_figures(stacked_learn, stacked_ga_only, out_dir=out_dir)


if __name__ == "__main__":
    main(seeds=range(5))
