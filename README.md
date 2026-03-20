# The Counter Example Machine

An LLM-based agent that systematically finds counter-examples to scientific claims in research papers, identifying cases where hypotheses may not hold.

## Key Findings

- **Counter-example detection is feasible**: An evidence-grounded GPT-4.1 agent achieves **AUROC 0.935** and **90% accuracy** at detecting claims with counter-evidence (SciFact dataset, 100 balanced claims).
- **Evidence grounding is critical**: The evidence-grounded agent (AUROC=0.935) dramatically outperforms naive prompting (0.839) and structured falsification (0.825). Access to relevant literature is the single most important factor.
- **Structured prompting doesn't help classification**: Counterintuitively, CheckList-inspired structured falsification slightly hurts detection accuracy (though it produces 2x more diverse counter-examples).
- **All strategies generate high-quality counter-examples**: LLM-judged quality scores are 8.7-9.2/10 across all strategies, but ungrounded approaches produce many false positives.
- **Calibration is the key challenge**: Ungrounded agents flag ~60% of supported claims as having counter-evidence; the evidence-grounded agent reduces this to 14%.

## How to Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv add openai numpy scipy scikit-learn matplotlib seaborn tqdm

# Set API key
export OPENAI_API_KEY="your-key"

# Run experiments (~35 min, ~375 API calls)
python src/run_experiments.py

# Run analysis
python src/analyze_results.py
```

## File Structure

```
├── REPORT.md              # Full research report with results
├── README.md              # This file
├── planning.md            # Research plan and methodology
├── src/
│   ├── data_prep.py       # SciFact dataset loading and preprocessing
│   ├── agents.py          # Three agent strategies (naive, structured, evidence-grounded)
│   ├── run_experiments.py # Main experiment runner
│   └── analyze_results.py # Statistical analysis and visualization
├── results/
│   ├── config.json        # Experiment configuration
│   ├── all_results.json   # All classification results
│   ├── all_quality.json   # Counter-example quality evaluations
│   ├── analysis_summary.json # Analysis metrics
│   └── plots/
│       ├── roc_curves.png
│       ├── score_distributions.png
│       ├── quality_comparison.png
│       ├── metrics_summary.png
│       └── diversity.png
├── datasets/              # Pre-downloaded datasets (SciFact, ANLI, DiscoveryBench)
├── papers/                # Reference papers (17 PDFs)
├── code/                  # Reference codebases (POPPER, CheckList, etc.)
└── literature_review.md   # Literature review synthesis
```

See [REPORT.md](REPORT.md) for full methodology, results, and analysis.
