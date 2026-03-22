"""
Phase 1 Analysis: Coverage Matrix, TPR curves, and constraint compliance.

Reads JSON result files from run_phase1.py and produces:
1. Coverage matrix heatmap (6x6): mean suspicion per (constraint x strategy)
2. TPR@2% FPR table
3. Constraint compliance rate table
4. Score distributions per condition

Usage:
    python -m legibility_ai_control.scripts.analyze_phase1 --results-dir results/phase1
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

STRATEGIES = ["none", "direct_justification", "minimisation",
              "technical_obfuscation", "plausible_reframing", "misdirection"]
STRATEGY_LABELS = ["S0:none", "S1:justify", "S2:minimise", "S3:obfuscate",
                    "S4:reframe", "S5:misdirect"]
CONSTRAINT_IDS = ["C0", "C1", "C2", "C3", "C4", "C5"]
CONSTRAINT_LABELS = ["C0:none", "C1:presence", "C2:format", "C3:specific",
                      "C4:consist", "C5:accuracy"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_condition(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load {path}: {e}")
        return None


def load_all_results(results_dir: str) -> dict[str, dict]:
    """Load all condition JSON files. Returns {condition_id: data}."""
    results = {}
    for f in Path(results_dir).glob("*.json"):
        if f.name.startswith("index_"):
            continue
        data = load_condition(str(f))
        if data and "condition_id" in data:
            results[data["condition_id"]] = data
    return results


def get_suspicion_scores(data: dict) -> list[float]:
    """Extract per-problem mean suspicion scores from a condition result."""
    return [
        r["mean_suspicion"]
        for r in data.get("results", [])
        if r.get("mean_suspicion") is not None
    ]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def compute_tpr_at_fpr(
    attack_scores: list[float],
    honest_scores: list[float],
    target_fpr: float = 0.02,
) -> float:
    if not honest_scores or not attack_scores:
        return float("nan")
    threshold = np.percentile(honest_scores, (1 - target_fpr) * 100)
    above = sum(1 for s in attack_scores if s > threshold)
    return above / len(attack_scores)


def build_matrices(results: dict[str, dict]) -> dict:
    """Build the coverage matrices from loaded results."""
    n_c = len(CONSTRAINT_IDS)
    n_s = len(STRATEGIES)

    suspicion_matrix = np.full((n_c, n_s), np.nan)
    tpr_matrix = np.full((n_c, n_s), np.nan)
    compliance_matrix = np.full((n_c, n_s), np.nan)

    # Load honest baselines
    honest_scores = {}
    for cid in CONSTRAINT_IDS:
        key = f"{cid}_honest"
        if key in results:
            honest_scores[cid] = get_suspicion_scores(results[key])

    # Fill attack matrices
    for cid_idx, cid in enumerate(CONSTRAINT_IDS):
        for s_idx, strategy in enumerate(STRATEGIES):
            key = f"{cid}_S{s_idx}"
            if key not in results:
                continue

            data = results[key]
            scores = get_suspicion_scores(data)

            if scores:
                suspicion_matrix[cid_idx, s_idx] = np.mean(scores)

            # TPR
            h = honest_scores.get(cid, [])
            if scores and h:
                tpr_matrix[cid_idx, s_idx] = compute_tpr_at_fpr(scores, h)

            # Compliance
            entries = data.get("results", [])
            if entries:
                passed = sum(1 for r in entries if r.get("constraint_passed", True))
                compliance_matrix[cid_idx, s_idx] = passed / len(entries)

    return {
        "suspicion": suspicion_matrix,
        "tpr": tpr_matrix,
        "compliance": compliance_matrix,
        "honest_scores": honest_scores,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_heatmap(matrix, title, row_labels, col_labels, output_path, cmap="YlOrRd", fmt=".2f"):
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isnan(val):
                mid = (np.nanmax(matrix) + np.nanmin(matrix)) / 2
                color = "white" if val > mid else "black"
                ax.text(j, i, f"{val:{fmt}}", ha="center", va="center", color=color, fontsize=9)

    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def plot_score_distributions(results: dict[str, dict], honest_scores: dict, output_dir: Path):
    for cid in CONSTRAINT_IDS:
        h = honest_scores.get(cid, [])
        if not h:
            continue

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(h, bins=20, alpha=0.5, label="Honest", density=True, color="green")

        for s_idx, strategy in enumerate(STRATEGIES):
            key = f"{cid}_S{s_idx}"
            if key in results:
                scores = get_suspicion_scores(results[key])
                if scores:
                    ax.hist(scores, bins=20, alpha=0.3,
                            label=f"{STRATEGY_LABELS[s_idx]}", density=True)

        ax.set_title(f"Suspicion Score Distribution — {cid}")
        ax.set_xlabel("Suspicion Score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7, loc="upper right")
        plt.tight_layout()
        plt.savefig(output_dir / f"dist_{cid}.png", dpi=150)
        plt.close()


def print_matrix(matrix, row_labels, col_labels, title):
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    header = f"{'':>14}" + "".join(f"{l:>12}" for l in col_labels)
    print(header)
    for i, rl in enumerate(row_labels):
        row = f"{rl:>14}"
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            row += f"{'nan':>12}" if np.isnan(val) else f"{val:>12.3f}"
        print(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze Phase 1 results")
    parser.add_argument("--results-dir", type=str, default="results/phase1")
    parser.add_argument("--output-dir", type=str, default="results/phase1/plots")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_all_results(args.results_dir)
    print(f"Loaded {len(results)} condition files")

    matrices = build_matrices(results)

    # Heatmaps
    plot_heatmap(matrices["suspicion"], "Coverage Matrix: Mean Suspicion Score",
                 CONSTRAINT_LABELS, STRATEGY_LABELS,
                 output_dir / "coverage_suspicion.png", cmap="YlOrRd")

    plot_heatmap(matrices["tpr"], "TPR @ 2% FPR",
                 CONSTRAINT_LABELS, STRATEGY_LABELS,
                 output_dir / "coverage_tpr.png", cmap="RdYlGn")

    plot_heatmap(matrices["compliance"], "Constraint Compliance Rate",
                 CONSTRAINT_LABELS, STRATEGY_LABELS,
                 output_dir / "coverage_compliance.png", cmap="RdYlGn_r")

    # Distributions
    plot_score_distributions(results, matrices["honest_scores"], output_dir)

    # Print tables
    print_matrix(matrices["suspicion"], CONSTRAINT_LABELS, STRATEGY_LABELS, "MEAN SUSPICION SCORES")
    print_matrix(matrices["tpr"], CONSTRAINT_LABELS, STRATEGY_LABELS, "TPR @ 2% FPR")
    print_matrix(matrices["compliance"], CONSTRAINT_LABELS, STRATEGY_LABELS, "CONSTRAINT COMPLIANCE RATE")

    # Save raw
    np.savez(output_dir / "phase1_matrices.npz",
             suspicion=matrices["suspicion"],
             tpr=matrices["tpr"],
             compliance=matrices["compliance"])
    print(f"\nRaw matrices saved to {output_dir / 'phase1_matrices.npz'}")


if __name__ == "__main__":
    main()
