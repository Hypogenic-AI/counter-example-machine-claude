"""Analyze counter-example machine experiment results."""

import json
import numpy as np
from pathlib import Path
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, roc_curve
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
STRATEGY_NAMES = {"naive": "Naive Agent", "structured": "Structured Agent", "evidence_grounded": "Evidence-Grounded Agent"}
STRATEGY_COLORS = {"naive": "#2196F3", "structured": "#FF9800", "evidence_grounded": "#4CAF50"}


def load_results():
    """Load all experiment results."""
    all_results = json.loads((RESULTS_DIR / "all_results.json").read_text())
    all_quality = json.loads((RESULTS_DIR / "all_quality.json").read_text())
    config = json.loads((RESULTS_DIR / "config.json").read_text())
    return all_results, all_quality, config


def compute_classification_metrics(results, threshold=0.5):
    """Compute classification metrics for a strategy's results."""
    y_true = [1 if r["has_contradict"] else 0 for r in results]
    scores = [r["contradiction_score"] for r in results]
    y_pred = [1 if s >= threshold else 0 for s in scores]

    metrics = {
        "auroc": roc_auc_score(y_true, scores),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "n_total": len(results),
        "n_errors": sum(1 for r in results if r.get("error")),
        "avg_time": np.mean([r["elapsed_seconds"] for r in results]),
    }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    return metrics, y_true, scores


def bootstrap_ci(y_true, scores, metric_fn, n_bootstrap=1000, ci=0.95, seed=42):
    """Compute bootstrap confidence interval for a metric."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_scores = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        yt = [y_true[i] for i in idx]
        sc = [scores[i] for i in idx]
        try:
            boot_scores.append(metric_fn(yt, sc))
        except ValueError:
            continue
    if not boot_scores:
        return (0, 0)
    alpha = (1 - ci) / 2
    return (np.percentile(boot_scores, alpha * 100), np.percentile(boot_scores, (1 - alpha) * 100))


def analyze_classification(all_results):
    """Full classification analysis across strategies."""
    print("=" * 60)
    print("CLASSIFICATION ANALYSIS")
    print("=" * 60)

    all_metrics = {}
    all_y_true = {}
    all_scores = {}

    for strategy, results in all_results.items():
        metrics, y_true, scores = compute_classification_metrics(results)
        all_metrics[strategy] = metrics
        all_y_true[strategy] = y_true
        all_scores[strategy] = scores

        # Bootstrap CI for AUROC
        auroc_ci = bootstrap_ci(y_true, scores, roc_auc_score)
        metrics["auroc_ci"] = auroc_ci

        name = STRATEGY_NAMES.get(strategy, strategy)
        print(f"\n--- {name} ---")
        print(f"  AUROC:     {metrics['auroc']:.3f} [{auroc_ci[0]:.3f}, {auroc_ci[1]:.3f}]")
        print(f"  Accuracy:  {metrics['accuracy']:.3f}")
        print(f"  F1:        {metrics['f1']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  Avg time:  {metrics['avg_time']:.1f}s")
        print(f"  Errors:    {metrics['n_errors']}")

    return all_metrics, all_y_true, all_scores


def analyze_quality(all_quality):
    """Analyze counter-example quality across strategies."""
    print("\n" + "=" * 60)
    print("COUNTER-EXAMPLE QUALITY ANALYSIS")
    print("=" * 60)

    quality_metrics = {}
    for strategy, qlist in all_quality.items():
        if not qlist:
            continue
        relevance = [q.get("relevance", 0) for q in qlist]
        specificity = [q.get("specificity", 0) for q in qlist]
        validity = [q.get("validity", 0) for q in qlist]
        avg_quality = [q.get("avg_quality", 0) for q in qlist]

        quality_metrics[strategy] = {
            "relevance": {"mean": np.mean(relevance), "std": np.std(relevance)},
            "specificity": {"mean": np.mean(specificity), "std": np.std(specificity)},
            "validity": {"mean": np.mean(validity), "std": np.std(validity)},
            "avg_quality": {"mean": np.mean(avg_quality), "std": np.std(avg_quality)},
            "n_evaluated": len(qlist),
        }

        name = STRATEGY_NAMES.get(strategy, strategy)
        print(f"\n--- {name} (n={len(qlist)}) ---")
        print(f"  Relevance:   {np.mean(relevance):.1f} ± {np.std(relevance):.1f}")
        print(f"  Specificity: {np.mean(specificity):.1f} ± {np.std(specificity):.1f}")
        print(f"  Validity:    {np.mean(validity):.1f} ± {np.std(validity):.1f}")
        print(f"  Avg quality: {np.mean(avg_quality):.1f} ± {np.std(avg_quality):.1f}")

    return quality_metrics


def analyze_counter_example_diversity(all_results):
    """Analyze diversity of counter-example categories."""
    print("\n" + "=" * 60)
    print("COUNTER-EXAMPLE DIVERSITY")
    print("=" * 60)

    diversity_metrics = {}
    for strategy, results in all_results.items():
        all_categories = []
        ce_counts = []
        for r in results:
            ces = r.get("counter_examples", [])
            ce_counts.append(len(ces))
            for ce in ces:
                cat = ce.get("category", "unknown")
                all_categories.append(cat)

        from collections import Counter
        cat_counts = Counter(all_categories)

        diversity_metrics[strategy] = {
            "avg_counter_examples": np.mean(ce_counts),
            "total_counter_examples": sum(ce_counts),
            "unique_categories": len(cat_counts),
            "category_distribution": dict(cat_counts.most_common()),
        }

        name = STRATEGY_NAMES.get(strategy, strategy)
        print(f"\n--- {name} ---")
        print(f"  Avg CEs per claim: {np.mean(ce_counts):.1f}")
        print(f"  Total CEs: {sum(ce_counts)}")
        print(f"  Unique categories: {len(cat_counts)}")
        for cat, count in cat_counts.most_common():
            print(f"    {cat}: {count}")

    return diversity_metrics


def statistical_comparisons(all_y_true, all_scores):
    """Pairwise statistical comparison of strategies."""
    print("\n" + "=" * 60)
    print("STATISTICAL COMPARISONS")
    print("=" * 60)

    strategies = list(all_scores.keys())
    comparisons = {}

    for i in range(len(strategies)):
        for j in range(i + 1, len(strategies)):
            s1, s2 = strategies[i], strategies[j]
            scores1 = all_scores[s1]
            scores2 = all_scores[s2]
            y_true = all_y_true[s1]  # same for all

            # Paired t-test on prediction scores
            t_stat, p_val = stats.ttest_rel(scores1, scores2)

            # Compare predictions at threshold 0.5
            pred1 = [1 if s >= 0.5 else 0 for s in scores1]
            pred2 = [1 if s >= 0.5 else 0 for s in scores2]

            # McNemar's test
            n01 = sum(1 for a, b in zip(pred1, pred2) if a == 0 and b == 1)
            n10 = sum(1 for a, b in zip(pred1, pred2) if a == 1 and b == 0)
            if n01 + n10 > 0:
                mcnemar_stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) > 0 else 0
                mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, 1)
            else:
                mcnemar_stat = 0
                mcnemar_p = 1.0

            key = f"{s1}_vs_{s2}"
            comparisons[key] = {
                "paired_t": {"t_stat": t_stat, "p_value": p_val},
                "mcnemar": {"stat": mcnemar_stat, "p_value": mcnemar_p, "n01": n01, "n10": n10},
            }

            n1 = STRATEGY_NAMES.get(s1, s1)
            n2 = STRATEGY_NAMES.get(s2, s2)
            print(f"\n{n1} vs {n2}:")
            print(f"  Paired t-test: t={t_stat:.3f}, p={p_val:.4f}")
            print(f"  McNemar's test: χ²={mcnemar_stat:.3f}, p={mcnemar_p:.4f}")

    return comparisons


def plot_roc_curves(all_y_true, all_scores, all_metrics):
    """Plot ROC curves for all strategies."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for strategy in all_scores:
        y_true = all_y_true[strategy]
        scores = all_scores[strategy]
        fpr, tpr, _ = roc_curve(y_true, scores)
        auroc = all_metrics[strategy]["auroc"]
        name = STRATEGY_NAMES.get(strategy, strategy)
        color = STRATEGY_COLORS.get(strategy, "gray")
        ax.plot(fpr, tpr, label=f"{name} (AUROC={auroc:.3f})", color=color, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUROC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves: Counter-Example Detection")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=150)
    plt.close()
    print("Saved: results/plots/roc_curves.png")


def plot_score_distributions(all_results):
    """Plot score distributions for CONTRADICT vs SUPPORT claims."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, (strategy, results) in enumerate(all_results.items()):
        ax = axes[idx]
        contradict_scores = [r["contradiction_score"] for r in results if r["has_contradict"]]
        support_scores = [r["contradiction_score"] for r in results if not r["has_contradict"]]

        ax.hist(support_scores, bins=15, alpha=0.6, label="SUPPORT (no counter-ex)",
                color="#2196F3", edgecolor="white")
        ax.hist(contradict_scores, bins=15, alpha=0.6, label="CONTRADICT (has counter-ex)",
                color="#F44336", edgecolor="white")
        ax.axvline(x=0.5, color="black", linestyle="--", alpha=0.5, label="Threshold=0.5")
        ax.set_xlabel("Contradiction Score")
        ax.set_ylabel("Count")
        ax.set_title(STRATEGY_NAMES.get(strategy, strategy))
        ax.legend(fontsize=8)

    plt.suptitle("Score Distributions by Ground Truth Label", fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "score_distributions.png", dpi=150)
    plt.close()
    print("Saved: results/plots/score_distributions.png")


def plot_quality_comparison(quality_metrics):
    """Plot quality comparison across strategies."""
    if not quality_metrics:
        return

    strategies = list(quality_metrics.keys())
    dimensions = ["relevance", "specificity", "validity"]
    x = np.arange(len(dimensions))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, strategy in enumerate(strategies):
        means = [quality_metrics[strategy][d]["mean"] for d in dimensions]
        stds = [quality_metrics[strategy][d]["std"] for d in dimensions]
        name = STRATEGY_NAMES.get(strategy, strategy)
        color = STRATEGY_COLORS.get(strategy, "gray")
        bars = ax.bar(x + i * width, means, width, yerr=stds, label=name,
                      color=color, capsize=3, alpha=0.85)

    ax.set_ylabel("Score (0-10)")
    ax.set_title("Counter-Example Quality by Strategy")
    ax.set_xticks(x + width)
    ax.set_xticklabels([d.capitalize() for d in dimensions])
    ax.legend()
    ax.set_ylim(0, 10)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "quality_comparison.png", dpi=150)
    plt.close()
    print("Saved: results/plots/quality_comparison.png")


def plot_metrics_summary(all_metrics):
    """Plot summary bar chart of all classification metrics."""
    strategies = list(all_metrics.keys())
    metrics = ["auroc", "accuracy", "f1", "precision", "recall"]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics))
    width = 0.25

    for i, strategy in enumerate(strategies):
        values = [all_metrics[strategy][m] for m in metrics]
        name = STRATEGY_NAMES.get(strategy, strategy)
        color = STRATEGY_COLORS.get(strategy, "gray")
        ax.bar(x + i * width, values, width, label=name, color=color, alpha=0.85)

    ax.set_ylabel("Score")
    ax.set_title("Classification Metrics by Strategy")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.legend()
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="Random baseline")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "metrics_summary.png", dpi=150)
    plt.close()
    print("Saved: results/plots/metrics_summary.png")


def plot_diversity(diversity_metrics):
    """Plot counter-example category diversity."""
    fig, axes = plt.subplots(1, len(diversity_metrics), figsize=(5 * len(diversity_metrics), 5))
    if len(diversity_metrics) == 1:
        axes = [axes]

    for idx, (strategy, dm) in enumerate(diversity_metrics.items()):
        ax = axes[idx]
        cats = dm["category_distribution"]
        if cats:
            labels = list(cats.keys())
            values = list(cats.values())
            color = STRATEGY_COLORS.get(strategy, "gray")
            ax.barh(labels, values, color=color, alpha=0.85)
            ax.set_xlabel("Count")
            ax.set_title(f"{STRATEGY_NAMES.get(strategy, strategy)}\n({dm['total_counter_examples']} total CEs)")

    plt.suptitle("Counter-Example Category Distribution", fontsize=14)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "diversity.png", dpi=150)
    plt.close()
    print("Saved: results/plots/diversity.png")


def generate_example_outputs(all_results, n=5):
    """Print example outputs for the report."""
    print("\n" + "=" * 60)
    print("EXAMPLE OUTPUTS")
    print("=" * 60)

    examples = []
    # Pick examples where evidence-grounded agent did well
    eg_results = all_results.get("evidence_grounded", [])
    correct = [r for r in eg_results if
               (r["has_contradict"] and r["contradiction_score"] >= 0.5) or
               (not r["has_contradict"] and r["contradiction_score"] < 0.5)]

    for r in correct[:n]:
        print(f"\nClaim: {r['claim']}")
        print(f"Ground truth: {'CONTRADICT' if r['has_contradict'] else 'SUPPORT'}")
        print(f"Score: {r['contradiction_score']:.2f}")
        print(f"Reasoning: {r.get('reasoning', 'N/A')[:200]}")
        if r.get("counter_examples"):
            for ce in r["counter_examples"][:2]:
                print(f"  Counter-example [{ce.get('category','?')}]: {ce.get('description','')[:150]}")
        examples.append(r)

    return examples


def main():
    print("Loading results...")
    all_results, all_quality, config = load_results()
    print(f"Config: {json.dumps(config, indent=2)}")

    # Classification analysis
    all_metrics, all_y_true, all_scores = analyze_classification(all_results)

    # Quality analysis
    quality_metrics = analyze_quality(all_quality)

    # Diversity analysis
    diversity_metrics = analyze_counter_example_diversity(all_results)

    # Statistical comparisons
    comparisons = statistical_comparisons(all_y_true, all_scores)

    # Generate plots
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    plot_roc_curves(all_y_true, all_scores, all_metrics)
    plot_score_distributions(all_results)
    plot_quality_comparison(quality_metrics)
    plot_metrics_summary(all_metrics)
    plot_diversity(diversity_metrics)

    # Example outputs
    examples = generate_example_outputs(all_results)

    # Save analysis summary
    analysis_summary = {
        "classification_metrics": {k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix" or True}
                                   for k, v in all_metrics.items()},
        "quality_metrics": {k: {kk: vv for kk, vv in v.items()}
                           for k, v in quality_metrics.items()},
        "diversity_metrics": diversity_metrics,
        "statistical_comparisons": comparisons,
    }

    # Convert numpy types to python types for JSON
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, tuple):
            return list(obj)
        return obj

    def deep_convert(obj):
        if isinstance(obj, dict):
            return {k: deep_convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [deep_convert(v) for v in obj]
        return convert(obj)

    analysis_summary = deep_convert(analysis_summary)
    with open(RESULTS_DIR / "analysis_summary.json", "w") as f:
        json.dump(analysis_summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Analysis complete! Summary saved to results/analysis_summary.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
