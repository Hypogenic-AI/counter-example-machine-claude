"""Run counter-example machine experiments on SciFact claims."""

import json
import os
import sys
import time
import random
import numpy as np
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_corpus, load_claims, build_evaluation_set
from agents import naive_agent, structured_agent, evidence_grounded_agent, evaluate_counter_example_quality

RESULTS_DIR = Path("results")
SEED = 42

random.seed(SEED)
np.random.seed(SEED)


def run_classification_experiment(eval_set, strategy_name, agent_fn, use_abstracts=False):
    """Run a single agent strategy on the evaluation set."""
    results = []
    total = len(eval_set)

    for i, item in enumerate(eval_set):
        print(f"  [{strategy_name}] Processing {i+1}/{total}: claim {item['id']}...", end="", flush=True)
        start_time = time.time()

        try:
            if use_abstracts:
                output = agent_fn(item["claim"], item.get("candidate_abstracts", []))
            else:
                output = agent_fn(item["claim"])

            elapsed = time.time() - start_time
            score = output.get("contradiction_score", 0.5)

            results.append({
                "claim_id": item["id"],
                "claim": item["claim"],
                "ground_truth": item["ground_truth_label"],
                "has_contradict": item["has_contradict"],
                "contradiction_score": score,
                "counter_examples": output.get("counter_examples", []),
                "reasoning": output.get("reasoning", ""),
                "full_output": {k: v for k, v in output.items() if k != "raw"},
                "elapsed_seconds": elapsed,
            })
            print(f" score={score:.2f} ({elapsed:.1f}s)")

        except Exception as e:
            print(f" ERROR: {e}")
            results.append({
                "claim_id": item["id"],
                "claim": item["claim"],
                "ground_truth": item["ground_truth_label"],
                "has_contradict": item["has_contradict"],
                "contradiction_score": 0.5,
                "counter_examples": [],
                "reasoning": f"Error: {str(e)}",
                "full_output": {},
                "elapsed_seconds": 0,
                "error": str(e),
            })

    return results


def run_quality_evaluation(results, eval_set, sample_size=30):
    """Evaluate counter-example quality on a sample of results."""
    # Sample claims that have counter-examples generated
    with_ce = [(r, e) for r, e in zip(results, eval_set) if r.get("counter_examples")]
    if len(with_ce) > sample_size:
        random.seed(SEED)
        with_ce = random.sample(with_ce, sample_size)

    quality_results = []
    for i, (r, e) in enumerate(with_ce):
        print(f"  Evaluating quality {i+1}/{len(with_ce)}...", end="", flush=True)
        try:
            q = evaluate_counter_example_quality(
                r["claim"], r["counter_examples"], e["ground_truth_label"]
            )
            quality_results.append({
                "claim_id": r["claim_id"],
                "ground_truth": e["ground_truth_label"],
                "num_counter_examples": len(r["counter_examples"]),
                **q,
            })
            print(f" quality={q.get('avg_quality', 0):.1f}")
        except Exception as ex:
            print(f" ERROR: {ex}")
            quality_results.append({
                "claim_id": r["claim_id"],
                "ground_truth": e["ground_truth_label"],
                "num_counter_examples": len(r["counter_examples"]),
                "relevance": 5, "specificity": 5, "validity": 5, "avg_quality": 5,
            })

    return quality_results


def main():
    print("=" * 60)
    print("Counter Example Machine — Experiments")
    print("=" * 60)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Model: gpt-4.1")
    print(f"Seed: {SEED}")
    print()

    # Load data
    print("Loading data...")
    corpus = load_corpus()
    claims = load_claims("dev")
    eval_set = build_evaluation_set(claims, corpus, max_claims=100, seed=SEED)
    print(f"  Evaluation set: {len(eval_set)} claims ({sum(1 for e in eval_set if e['has_contradict'])} CONTRADICT, {sum(1 for e in eval_set if not e['has_contradict'])} SUPPORT)")
    print()

    # Save eval set
    with open(RESULTS_DIR / "eval_set.json", "w") as f:
        json.dump(eval_set, f, indent=2)

    all_results = {}

    # Experiment 1: Naive Agent
    print("=" * 40)
    print("Experiment 1: Naive Agent")
    print("=" * 40)
    naive_results = run_classification_experiment(eval_set, "naive", naive_agent)
    all_results["naive"] = naive_results
    with open(RESULTS_DIR / "naive_results.json", "w") as f:
        json.dump(naive_results, f, indent=2)
    print()

    # Experiment 2: Structured Agent
    print("=" * 40)
    print("Experiment 2: Structured Agent")
    print("=" * 40)
    structured_results = run_classification_experiment(eval_set, "structured", structured_agent)
    all_results["structured"] = structured_results
    with open(RESULTS_DIR / "structured_results.json", "w") as f:
        json.dump(structured_results, f, indent=2)
    print()

    # Experiment 3: Evidence-Grounded Agent
    print("=" * 40)
    print("Experiment 3: Evidence-Grounded Agent")
    print("=" * 40)
    grounded_results = run_classification_experiment(
        eval_set, "evidence_grounded", evidence_grounded_agent, use_abstracts=True
    )
    all_results["evidence_grounded"] = grounded_results
    with open(RESULTS_DIR / "evidence_grounded_results.json", "w") as f:
        json.dump(grounded_results, f, indent=2)
    print()

    # Quality evaluation for each strategy
    print("=" * 40)
    print("Quality Evaluation")
    print("=" * 40)
    quality = {}
    for strategy_name, results in all_results.items():
        print(f"\n--- {strategy_name} ---")
        q = run_quality_evaluation(results, eval_set, sample_size=25)
        quality[strategy_name] = q
        with open(RESULTS_DIR / f"{strategy_name}_quality.json", "w") as f:
            json.dump(q, f, indent=2)

    # Save all results
    with open(RESULTS_DIR / "all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    with open(RESULTS_DIR / "all_quality.json", "w") as f:
        json.dump(quality, f, indent=2)

    # Save config
    config = {
        "seed": SEED,
        "model": "gpt-4.1",
        "n_eval_claims": len(eval_set),
        "n_contradict": sum(1 for e in eval_set if e["has_contradict"]),
        "n_support": sum(1 for e in eval_set if not e["has_contradict"]),
        "strategies": ["naive", "structured", "evidence_grounded"],
        "quality_sample_size": 25,
        "timestamp": datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 60)
    print("All experiments complete! Results saved to results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
