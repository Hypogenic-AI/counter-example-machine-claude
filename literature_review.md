# Literature Review: The Counter Example Machine

## Research Area Overview

The Counter Example Machine sits at the intersection of several active research areas: (1) automated hypothesis validation/falsification, (2) adversarial testing and robustness evaluation, (3) probing classifier limitations, and (4) reproducibility in ML-based science. The core idea is to build an agent that systematically finds counter-examples to fixed hypotheses in research papers — identifying cases where probes are inaccurate, domains where proposed techniques fail but are not reported, or claims that do not hold under different conditions.

## Key Papers

### 1. POPPER: Automated Hypothesis Validation with Agentic Sequential Falsifications (Huang et al., 2025)

**Most directly relevant work.** POPPER is an agentic framework that validates free-form hypotheses using LLM agents that design and execute falsification experiments.

- **Methodology**: Two LLM agents — an Experiment Design Agent that proposes testable sub-hypotheses and an Experiment Execution Agent that implements experiments via Python code. Uses e-values (not p-values) for sequential evidence aggregation with strict Type-I error control.
- **Datasets Used**: TargetVal (biology, ~85M records from GTEx, GWAS, BioGrid), DiscoveryBench (6 domains: sociology, biology, humanities, economics, engineering, meta-science)
- **Key Results**: Controls Type-I error at α=0.1 across all domains. Power of 0.638 on DiscoveryBench, 0.580 on TargetVal-IL2, 0.591 on TargetVal-IFNG. Matches human expert performance while being 9.7x faster.
- **Failure Modes**: Misinterpreted p-values (35.9%), ineffective experiment design (28.1%), implication breaks (17.2%), incorrect test implementation (8.6%)
- **Code**: https://github.com/snap-stanford/POPPER
- **Relevance**: POPPER validates hypotheses; a Counter Example Machine would specifically seek to *falsify* them by finding contexts where they fail. POPPER's architecture (design agent + execution agent + statistical aggregation) is directly adaptable.

### 2. CheckList: Beyond Accuracy: Behavioral Testing of NLP Models (Ribeiro et al., 2020)

- **Methodology**: Software-testing-inspired framework with three test types: Minimum Functionality Tests (MFT), Invariance Tests (INV), and Directional Expectation Tests (DIR). Tests are organized by linguistic capabilities.
- **Key Results**: Identified critical failures in both commercial (Google, Microsoft, Amazon) and SOTA models. Users created 198 test cases per test vs 7.3 unaided. ACL 2020 Best Paper.
- **Relevance**: Provides the *methodology* for systematic counter-example generation. The test type taxonomy (MFT/INV/DIR) maps directly to counter-example strategies for research claims.

### 3. Adversarial NLI (Nie et al., 2020)

- **Methodology**: Iterative human-and-model-in-the-loop adversarial data collection across 3 rounds of increasing difficulty.
- **Datasets**: R1: 16.9K, R2: 45.5K, R3: 100.5K premise-hypothesis pairs
- **Key Results**: Even SOTA models struggle on R3. The iterative adversarial approach is more effective than static benchmarks at finding model weaknesses.
- **Relevance**: Demonstrates that counter-examples can be systematically generated to expose model failures. The adversarial loop (find failures → retrain → find harder failures) is a key pattern.

### 4. Probing Classifiers: Promises, Shortcomings, and Advances (Belinkov, 2021)

- **Key Issues Identified**: (a) High probe accuracy doesn't necessarily mean the model *uses* the property, (b) powerful probes can extract information from random representations, (c) need for control tasks and proper baselines.
- **Relevance**: Probing classifiers are a prime target for counter-examples. A counter-example machine could test whether probe accuracy claims hold across different datasets, model variants, or with proper control conditions.

### 5. Probing Classifiers are Unreliable for Concept Removal and Detection (Kumar et al., 2022)

- **Key Finding**: Probing classifiers used as proxies for concept presence are fundamentally unreliable. Even with 100% probe accuracy, the probe may use non-concept features. Concept removal methods can be counter-productive.
- **Relevance**: Direct evidence that probes fail in specific, systematic ways — exactly the kind of counter-example the system should find.

### 6. Leakage and the Reproducibility Crisis in ML-based Science (Kapoor & Narayanan, 2023)

- **Key Finding**: Data leakage found in 294 papers across 17 fields. Taxonomy of 8 types of leakage. Case study: civil war prediction claims overturned when leakage is fixed.
- **Relevance**: The counter-example machine's primary use case — finding cases where published ML results don't hold due to methodological issues like data leakage.

### 7. The AI Scientist (Lu et al., 2024) and AI Scientist-v2 (2025)

- **Key Limitations**: 42% of experiments failed due to coding errors. Poor novelty assessment. Limited hypothesis depth. Misclassified established concepts as novel.
- **Relevance**: AI-generated scientific claims need verification. A counter-example machine would be a natural complement — verifying/falsifying claims produced by automated scientific discovery systems.

### 8. Stress Testing and Robustness Papers

Multiple papers demonstrate systematic approaches to finding where ML systems fail:
- **Stumbling Blocks (Wang et al., 2024)**: Text detectors fail under adversarial attacks, with 35% average performance drop.
- **Stress-Testing ML Pipelines (2025)**: Framework for injecting data quality issues to test ML pipeline robustness.
- **Benchmarking is Broken (2025)**: Benchmark saturation leads to misleading SOTA claims; metrics become stale snapshots.

## Common Methodologies

| Method | Used In | Description |
|--------|---------|-------------|
| Sequential falsification | POPPER | Design experiments to refute hypotheses one at a time |
| Behavioral testing (MFT/INV/DIR) | CheckList | Systematic test generation from templates |
| Human-in-the-loop adversarial | ANLI | Humans write examples that fool models |
| Statistical testing (e-values) | POPPER | Aggregate evidence with Type-I error control |
| Automated code execution | POPPER, AI Scientist | LLM writes and runs experiments |
| Data leakage detection | Kapoor & Narayanan | Systematic audit of data handling in papers |

## Standard Baselines

- **CodeGen**: Direct code generation for hypothesis testing
- **ReAct**: Iterative reasoning + action coding framework
- **Self-Refine**: CodeGen with critic-based refinement
- **Fisher's Combined Test**: Classical p-value aggregation (weaker than e-values)
- **Human experts**: PhD-level domain scientists (POPPER matched their performance)

## Evaluation Metrics

- **Type-I Error Rate**: Probability of falsely validating a null hypothesis (target: ≤ α)
- **Power**: Probability of correctly validating a true alternative hypothesis
- **Precision/Recall/F1**: For claim verification tasks (SciFact, FEVER)
- **Attack Success Rate**: For adversarial/stress testing approaches
- **Test Coverage**: Number and diversity of test cases generated (CheckList)

## Datasets in the Literature

| Dataset | Papers Using It | Task |
|---------|----------------|------|
| TargetVal (IL2, IFNG) | POPPER | Gene-phenotype hypothesis validation |
| DiscoveryBench | POPPER, others | Multi-domain hypothesis discovery |
| SciFact | Claim verification papers | Scientific claim verification |
| ANLI (R1-R3) | NLI research | Adversarial natural language inference |
| FEVER | Fact checking research | Fact extraction and verification |

## Gaps and Opportunities

1. **No existing system focuses specifically on counter-example generation for research paper claims.** POPPER validates hypotheses; CheckList tests models; ANLI generates adversarial NLI examples. None specifically target finding counter-examples to published research claims.

2. **Probing classifier failures are documented but not systematically exploited.** We know probes can be unreliable, but no automated system searches for specific domains/conditions where published probe results fail.

3. **Reproducibility issues are identified post-hoc but rarely prevented.** Kapoor & Narayanan found leakage in 294 papers, but detection was manual. Automating this would be transformative.

4. **AI-generated scientific claims lack automated verification.** AI Scientist produces papers with 42% experiment failure rate and poor novelty assessment. A counter-example machine would provide automated quality control.

5. **Cross-domain testing is rare.** Most papers evaluate on specific benchmarks. Finding that a technique fails on a different domain is a high-value counter-example type.

## Recommendations for Experiment

Based on the literature review:

- **Primary datasets**: SciFact (scientific claim verification with evidence), DiscoveryBench (multi-domain hypothesis testing), ANLI (adversarial counter-example paradigm)
- **Primary baseline**: POPPER framework (directly adaptable for counter-example generation)
- **Recommended approach**: Combine POPPER's sequential falsification with CheckList's systematic test taxonomy. Use an LLM agent to:
  1. Parse claims from research papers
  2. Generate testable counter-hypotheses (where would this claim fail?)
  3. Design and execute experiments to find counter-examples
  4. Aggregate evidence with statistical rigor
- **Recommended metrics**: Type-I error rate, power, counter-example discovery rate, diversity of counter-examples found
- **Key consideration**: The system should find *genuine* counter-examples (where claims truly don't hold) rather than adversarial perturbations. This distinguishes it from standard adversarial ML.
