"""Print the numbers quoted in the abstract, computed from the saved logs in runs/."""
import numpy as np

import analysis as A
from experiment import load_logs, stack_logs

EARLY_GENS = slice(0, 5)  # reference generations, same as the figures


def final_gen(values: np.ndarray) -> float:
    """Median over all individuals in the last generation."""
    return float(np.median(A._as_gen_pop_batch(values)[-1]))


def summarize(log_learn: dict, log_ga_only: dict, X: np.ndarray) -> list[float]:
    """Final-generation numbers for one seed, or for all seeds stacked."""
    # Fig 2b: agreement with the early learners' end-of-life policy
    early_learned = A._as_gen_pop_batch(log_learn["learned"])[EARLY_GENS].reshape(-1, A.GENOME_SIZE)
    reference = A.consensus_actions(early_learned, X)

    # Fig 2: action-centred cosine between genome drift and the early learned weight change
    target = A.center_over_actions(A.mean_learned_delta(log_learn, EARLY_GENS))

    results = []
    for log in (log_learn, log_ga_only):
        drift = A.center_over_actions(A.genome_drift(log))
        results += [final_gen(log["fitness"]),
                    final_gen(A.policy_agreement_over_time(log, reference, X)),
                    A.cosine_similarity_over_time(drift, target)[-1]]
    innate = A._as_gen_pop_batch(log_learn["innate_fitness"])
    return results + [float(np.median(innate[0])), float(np.median(innate[-1]))]


def main(n_seeds: int = 5) -> None:
    X = A.sample_state_features()
    runs = [load_logs(f"runs/seed_{s}.npz") for s in range(n_seeds)]
    pooled = (stack_logs([L for L, _ in runs]), stack_logs([G for _, G in runs]))

    print("Final generation, medians. L = GA+learning, GA = GA only.\n")
    print(f"{'':8}{'fit L':>7}{'agree L':>9}{'cos L':>7}{'fit GA':>8}{'agree GA':>10}{'cos GA':>8}"
          f"{'innate gen1':>13}{'innate end':>12}")
    rows = [(f"seed {s}", L, G) for s, (L, G) in enumerate(runs)] + [("pooled", *pooled)]
    for name, L, G in rows:
        fL, aL, cL, fG, aG, cG, i0, i1 = summarize(L, G, X)
        print(f"{name:8}{fL:7.1f}{aL:9.2f}{cL:7.2f}{fG:8.1f}{aG:10.2f}{cG:8.2f}{i0:13.1f}{i1:12.1f}")


if __name__ == "__main__":
    main()