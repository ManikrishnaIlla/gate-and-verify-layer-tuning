"""
Phase 2/3: Convergence analysis.

Reads the importance_log.jsonl files produced by train_with_monitoring.py,
measures ranking stability across successive checkpoints (Spearman, Kendall
Tau, Top-k overlap), and applies the pre-registered convergence rule:

    "stable" = Spearman >= 0.9 held for 3 consecutive checkpoints in a row

This threshold is fixed in config.py and was chosen BEFORE looking at any
results, so it can't be accused of being picked after the fact to make the
numbers look good.

Usage:
    python convergence_analysis.py --model bert-large --dataset sst2 --seed 42
    python convergence_analysis.py --model bert-large --dataset sst2 --all-seeds
"""

import argparse

from scipy.stats import spearmanr, kendalltau

import config
from utils import JsonLogger, save_json


def top_k_overlap(ranking_a: list, ranking_b: list, k: int) -> float:
    """Fraction of the top-k layers shared between two rankings (0.0-1.0)."""
    set_a, set_b = set(ranking_a[:k]), set(ranking_b[:k])
    return len(set_a & set_b) / k


def compute_stability_series(importance_records: list, k: int) -> list:
    """For each consecutive pair of checkpoints, compute Spearman, Kendall
    Tau, and Top-k overlap between their rankings. Returns one record per
    consecutive pair (so N checkpoints -> N-1 stability records)."""
    series = []
    for i in range(1, len(importance_records)):
        prev, curr = importance_records[i - 1], importance_records[i]
        prev_layers = sorted(prev["importance"].keys())
        curr_layers = sorted(curr["importance"].keys())
        assert prev_layers == curr_layers, "Layer sets differ between checkpoints - bug upstream"

        prev_scores = [prev["importance"][l] for l in prev_layers]
        curr_scores = [curr["importance"][l] for l in curr_layers]

        rho, _ = spearmanr(prev_scores, curr_scores)
        tau, _ = kendalltau(prev_scores, curr_scores)
        overlap = top_k_overlap(prev["ranking"], curr["ranking"], k)

        series.append({
            "step_from": prev["step"],
            "step_to": curr["step"],
            "pct_from": prev["pct_of_training"],
            "pct_to": curr["pct_of_training"],
            "spearman": rho,
            "kendall_tau": tau,
            "top_k_overlap": overlap,
        })
    return series


def detect_convergence_step(stability_series: list) -> dict:
    """Apply the pre-registered rule: Spearman >= threshold for N consecutive
    checkpoints. Returns the step at which stability was first reached, or
    None if it never converged within this run."""
    threshold = config.CONVERGENCE_SPEARMAN_THRESHOLD
    needed = config.CONVERGENCE_CONSECUTIVE_CHECKPOINTS

    run_length = 0
    for i, record in enumerate(stability_series):
        if record["spearman"] >= threshold:
            run_length += 1
        else:
            run_length = 0
        if run_length >= needed:
            # Converged as of the checkpoint `needed` steps back from here
            convergence_idx = i - needed + 1
            return {
                "converged": True,
                "convergence_step": stability_series[convergence_idx]["step_from"],
                "convergence_pct": stability_series[convergence_idx]["pct_from"],
            }
    return {"converged": False, "convergence_step": None, "convergence_pct": None}


def analyze_run(model_key: str, dataset_name: str, seed: int) -> dict:
    k = config.MODELS[model_key]["top_k"]
    in_dir = config.get_output_dir(model_key, dataset_name, "monitored", seed)
    records = JsonLogger(in_dir / "importance_log.jsonl").read_all()
    records.sort(key=lambda r: r["step"])

    if len(records) < 2:
        raise ValueError(f"Not enough checkpoints found in {in_dir} - run "
                          f"train_with_monitoring.py first.")

    stability_series = compute_stability_series(records, k)
    convergence = detect_convergence_step(stability_series)

    # POC question: if we had committed at the step the gate fired, would the
    # selected layers have matched the end-of-training ones?
    early_info = {"ranking_at_convergence": None, "top_k_overlap_early_vs_final": None}
    if convergence["converged"]:
        early = next(r for r in records if r["step"] == convergence["convergence_step"])
        early_info = {
            "ranking_at_convergence": early["ranking"],
            "top_k_overlap_early_vs_final": top_k_overlap(early["ranking"], records[-1]["ranking"], k),
        }

    result = {
        "model": model_key,
        "dataset": dataset_name,
        "seed": seed,
        "num_checkpoints": len(records),
        "stability_series": stability_series,
        **convergence,
        **early_info,
        "final_ranking": records[-1]["ranking"],
    }

    out_dir = config.get_output_dir(model_key, dataset_name, "convergence_analysis", seed)
    save_json(result, out_dir / "convergence_result.json")
    print(f"[{model_key}/{dataset_name}/seed{seed}] "
          f"converged={convergence['converged']} at step={convergence['convergence_step']} "
          f"({convergence['convergence_pct']}% of training)")
    print(f"Final ranking (most -> least important layer): {records[-1]['ranking']}")
    if early_info["top_k_overlap_early_vs_final"] is not None:
        print(f"Top-{k} overlap, ranking at gate vs final: {early_info['top_k_overlap_early_vs_final']:.2f}")
    return result


def ranking_to_positions(ranking: list) -> list:
    """Turn an ordering like [7, 3, 0, ...] (layer ids, best first) into one
    rank POSITION per layer, indexed by layer id. Spearman must be computed on
    these - correlating the raw orderings compares layer ids sitting at each
    position, which is not a rank correlation."""
    pos = {layer: i for i, layer in enumerate(ranking)}
    return [pos[layer] for layer in sorted(pos)]


def analyze_across_seeds(model_key: str, dataset_name: str) -> None:
    """Phase 3: compare final rankings across seeds to measure ranking
    variance - i.e. is the SAME ranking reached regardless of random seed?"""
    results = [analyze_run(model_key, dataset_name, seed) for seed in config.SEEDS]

    final_rankings = [r["final_ranking"] for r in results]
    pairwise_agreements = []
    for i in range(len(final_rankings)):
        for j in range(i + 1, len(final_rankings)):
            rho, _ = spearmanr(ranking_to_positions(final_rankings[i]),
                                ranking_to_positions(final_rankings[j]))
            pairwise_agreements.append(rho)

    avg_agreement = sum(pairwise_agreements) / len(pairwise_agreements) if pairwise_agreements else None
    all_converged = all(r["converged"] for r in results)

    summary = {
        "model": model_key,
        "dataset": dataset_name,
        "seeds": config.SEEDS,
        "final_rankings_per_seed": final_rankings,
        "avg_pairwise_spearman_across_seeds": avg_agreement,
        "all_seeds_converged": all_converged,
        "convergence_steps_per_seed": [r["convergence_step"] for r in results],
    }
    out_dir = config.RESULTS_DIR / model_key / dataset_name / "convergence_analysis"
    save_json(summary, out_dir / "seed_variance_summary.json")
    print(f"\n=== Seed variance summary [{model_key}/{dataset_name}] ===")
    print(f"Avg pairwise Spearman agreement across seeds: {avg_agreement}")
    print(f"All seeds converged: {all_converged}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(config.MODELS.keys()), default=config.PRIMARY_MODEL)
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()), default=config.PRIMARY_DATASET)
    parser.add_argument("--seed", type=int, default=config.SEEDS[0])
    parser.add_argument("--all-seeds", action="store_true",
                         help="Analyze all seeds in config.SEEDS and compute cross-seed variance")
    args = parser.parse_args()

    if args.all_seeds:
        analyze_across_seeds(args.model, args.dataset)
    else:
        analyze_run(args.model, args.dataset, args.seed)
