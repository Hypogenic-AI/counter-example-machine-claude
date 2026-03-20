# Research Plan: The Counter Example Machine

## Motivation & Novelty Assessment

### Why This Research Matters
Published research papers often present results on specific benchmarks and domains, but fail to report conditions where their techniques break down. An automated "Counter Example Machine" — an agent that systematically finds cases where paper claims don't hold — would serve as a scientific quality control tool. This is practically important: Kapoor & Narayanan (2023) found data leakage in 294 papers across 17 fields, and the AI Scientist has a 42% experiment failure rate.

### Gap in Existing Work
Per the literature review: POPPER validates hypotheses via sequential falsification but doesn't specifically generate adversarial counter-examples. CheckList provides systematic testing methodology but targets NLP models, not paper claims. No existing system combines claim extraction + structured counter-example generation + evidence-grounded verification for research papers.

### Our Novel Contribution
We build and evaluate an LLM-based agent that takes a scientific claim and generates structured counter-examples — identifying boundary conditions, domain limitations, and contradicting evidence. We compare multiple agent strategies (naive prompting, structured falsification inspired by CheckList, and evidence-grounded search) using SciFact as ground truth.

### Experiment Justification
- **Experiment 1 (Claim-level classification)**: Can the agent distinguish claims that have counter-evidence from those that don't? This tests the basic feasibility of automated counter-example detection.
- **Experiment 2 (Counter-example generation quality)**: For claims with known contradictions, how good are the generated counter-examples? This measures the agent's reasoning quality.
- **Experiment 3 (Strategy comparison)**: Does structured falsification (CheckList-style categories) outperform naive prompting? This tests whether systematic strategies help.
- **Experiment 4 (Evidence retrieval)**: When given a corpus, can the agent find the actual contradicting evidence? This tests grounded counter-example generation.

## Research Question
Can an LLM agent systematically find counter-examples to scientific claims, and does structured falsification methodology improve over naive prompting?

## Hypothesis Decomposition
1. **H1**: An LLM agent can distinguish claims with counter-evidence from those without, above chance level.
2. **H2**: Structured counter-example generation (using test categories: boundary conditions, domain transfer, negation, scale effects) produces higher-quality counter-examples than naive prompting.
3. **H3**: Evidence-grounded generation (agent retrieves from corpus) finds genuine counter-examples more reliably than generation without evidence access.

## Proposed Methodology

### Approach
Use SciFact dataset which has claims labeled SUPPORT/CONTRADICT with evidence sentences. Test three agent strategies using a real LLM (GPT-4.1 via OpenAI API):

1. **Naive Agent**: Direct prompt asking "generate counter-examples for this claim"
2. **Structured Agent**: Uses CheckList-inspired categories to systematically probe for counter-examples across dimensions (boundary conditions, domain specificity, temporal validity, population generalizability, methodological sensitivity)
3. **Evidence-Grounded Agent**: Given relevant abstracts, must identify contradicting evidence and explain why

### Baselines
- Random baseline (random classification of claims)
- Majority class baseline
- Direct LLM prompting without agent structure

### Evaluation Metrics
- **Binary classification**: AUROC, F1, precision, recall for identifying claims with counter-evidence
- **Counter-example quality**: LLM-judged relevance, specificity, and validity (using a separate evaluator model)
- **Evidence retrieval**: Precision@k for finding correct contradicting sentences
- **Diversity**: Number of distinct counter-example categories generated

### Statistical Analysis Plan
- Bootstrap confidence intervals (n=1000) for all metrics
- McNemar's test for pairwise strategy comparison
- Cohen's kappa for inter-rater agreement on quality judgments

## Expected Outcomes
- H1: Expect AUROC > 0.65 for claim-level classification (above 0.5 random baseline)
- H2: Expect structured agent to produce 20%+ more specific counter-examples
- H3: Expect evidence-grounded agent to achieve highest precision

## Timeline and Milestones
1. Data preparation and agent implementation: 60 min
2. Run experiments: 60 min
3. Analysis and visualization: 30 min
4. Documentation: 30 min

## Potential Challenges
- API rate limits → implement retry with backoff
- LLM may hallucinate counter-evidence → evaluate with ground truth
- SciFact domain (biomedical) may not generalize → acknowledge as limitation

## Success Criteria
- All three agent strategies implemented and evaluated
- Statistical comparison with confidence intervals
- Clear evidence for or against each hypothesis
- Comprehensive error analysis with examples
