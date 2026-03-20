# Resources Catalog

## Summary
This document catalogs all resources gathered for the Counter Example Machine research project, including papers, datasets, and code repositories. The project investigates building an agent that systematically finds counter-examples to fixed hypotheses in research papers.

## Papers
Total papers downloaded: 17

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| POPPER: Automated Hypothesis Validation | Huang et al. | 2025 | papers/2502.09858_popper_agentic_falsification.pdf | Core reference: agentic falsification framework |
| Hypothesis Generation & Validation Survey | Kulkarni et al. | 2025 | papers/2505.04651_hypothesis_generation_validation_survey.pdf | Comprehensive survey of field |
| CheckList: Behavioral Testing of NLP | Ribeiro et al. | 2020 | papers/2005.04118_checklist_behavioral_testing.pdf | Systematic model failure testing |
| Adversarial NLI | Nie et al. | 2020 | papers/1910.14599_adversarial_nli.pdf | Adversarial counter-example generation |
| Probing Classifiers: Shortcomings | Belinkov | 2021 | papers/2102.12452_probing_classifiers_shortcomings.pdf | Probe methodology limitations |
| Probing Classifiers are Unreliable | Kumar et al. | 2022 | papers/2207.04153_probing_classifiers_unreliable.pdf | Probe unreliability for concepts |
| AI Scientist v1 | Lu et al. | 2024 | papers/2408.06292_ai_scientist_v1.pdf | Automated scientific discovery |
| AI Scientist v2 | Yamada et al. | 2025 | papers/2504.08066_ai_scientist_v2.pdf | Improved scientific discovery |
| Evaluating AI Scientist | Various | 2025 | papers/2502.14297_evaluating_ai_scientist.pdf | Critical evaluation of AI Scientist |
| Agentic AI for Scientific Discovery | Various | 2025 | papers/2503.08979_agentic_ai_scientific_discovery.pdf | Survey of agentic AI |
| Leakage & Reproducibility Crisis | Kapoor & Narayanan | 2023 | papers/2207.07048_leakage_reproducibility_crisis.pdf | Data leakage in 294 papers |
| What is Reproducibility in ML? | Desai et al. | 2024 | papers/2407.10239_what_is_reproducibility_ml.pdf | Reproducibility framework |
| ML Robustness Primer | Various | 2024 | papers/2404.00897_ml_robustness_primer.pdf | Robustness evaluation overview |
| Stress Testing Text Detectors | Wang et al. | 2024 | papers/2402.11638_stress_testing_text_detectors.pdf | Adversarial stress testing |
| Stress-Testing ML Pipelines | Various | 2025 | papers/2506.01230_stress_testing_ml_pipelines.pdf | Pipeline robustness testing |
| Benchmarking is Broken | Various | 2025 | papers/2510.07575_benchmarking_is_broken.pdf | Benchmark saturation critique |
| Benchmark2: Systematic Evaluation | Various | 2026 | papers/2601.03986_benchmark2_systematic_eval.pdf | Benchmark quality metrics |

See papers/README.md for detailed descriptions.

## Datasets
Total datasets downloaded: 3

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| SciFact | Allen AI | 1,409 claims + 5,183 abstracts | Scientific claim verification | datasets/scifact/ | Expert-annotated SUPPORT/CONTRADICT labels |
| ANLI | Facebook Research | 162,865 examples (3 rounds) | Adversarial NLI | datasets/anli/ | Increasing difficulty R1→R3 |
| DiscoveryBench | Allen AI | 264 tasks, 6 domains | Hypothesis discovery | datasets/discoverybench/ | Used by POPPER benchmark |

See datasets/README.md for detailed descriptions and download instructions.

## Code Repositories
Total repositories cloned: 4

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| POPPER | github.com/snap-stanford/POPPER | Hypothesis falsification framework | code/popper/ | Primary codebase to build on |
| AI-Scientist | github.com/SakanaAI/AI-Scientist | Automated scientific discovery | code/ai-scientist/ | Source of claims to test |
| CheckList | github.com/marcotcr/checklist | Behavioral NLP testing | code/checklist/ | Testing methodology reference |
| ANLI | github.com/facebookresearch/anli | Adversarial NLI baselines | code/anli/ | Baseline models |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
1. Used web search across arXiv, Semantic Scholar, and Google Scholar
2. Key search queries:
   - "counter-example generation research hypotheses adversarial testing"
   - "automated falsification scientific hypotheses AI agent"
   - "probing classifiers failures limitations counter-examples"
   - "LLM agent scientific discovery verification"
   - "stress testing machine learning claims robustness"
   - "benchmark saturation ML claims distribution shift"
3. Focused on papers from 2020-2025, with emphasis on 2024-2025
4. Prioritized papers with available code and datasets

### Selection Criteria
- Direct relevance to counter-example generation for research claims
- Availability of code implementations
- Quality of evaluation methodology (statistical rigor preferred)
- Recency (preference for 2024-2025 work)
- Cross-domain applicability

### Challenges Encountered
- Paper-finder service was unavailable; relied on web search
- SciFact HuggingFace loader broken (used S3 download instead)
- No single existing system does exactly what the Counter Example Machine proposes

### Gaps and Workarounds
- **No existing counter-example-for-papers dataset**: Will need to construct evaluation from SciFact (claims with CONTRADICT labels) and DiscoveryBench (hypotheses with known ground truth)
- **No direct baseline**: POPPER is the closest but focuses on validation, not adversarial counter-example search. Will adapt its framework.

## Recommendations for Experiment Design

1. **Primary dataset(s)**:
   - **SciFact** for scientific claim verification (has SUPPORT/CONTRADICT labels)
   - **DiscoveryBench** for multi-domain hypothesis testing (used by POPPER)
   - ANLI as supplementary for adversarial methodology insights

2. **Baseline methods**:
   - POPPER framework (adapted for counter-example search)
   - Direct LLM prompting (ask model to generate counter-examples)
   - ReAct-based agent (reason + code execution)
   - CheckList-style systematic testing

3. **Evaluation metrics**:
   - Counter-example discovery rate (how many valid counter-examples found)
   - Precision (are found counter-examples genuine?)
   - Diversity (do counter-examples cover different failure modes?)
   - Type-I error rate (statistical rigor of claims)
   - Time efficiency vs. human experts

4. **Code to adapt/reuse**:
   - POPPER's experiment design + execution agent architecture
   - POPPER's sequential e-value framework for statistical aggregation
   - CheckList's test type taxonomy for structuring counter-examples
