"""Counter-example machine agent strategies using OpenAI API."""

import json
import os
import time
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "gpt-4.1"


def call_llm(messages, temperature=0.3, max_tokens=1500):
    """Call OpenAI API with retry logic."""
    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < 4:
                wait = 2 ** attempt
                print(f"  API error (attempt {attempt+1}): {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def naive_agent(claim: str) -> dict:
    """Strategy 1: Naive direct prompting — ask LLM to find counter-examples."""
    messages = [
        {"role": "system", "content": (
            "You are a scientific counter-example finder. Given a scientific claim, "
            "your job is to assess whether the claim is likely to have counter-examples "
            "or contradicting evidence. Think carefully about the claim."
        )},
        {"role": "user", "content": f"""Scientific claim: "{claim}"

Analyze this claim and determine:
1. How likely is it that this claim has counter-examples or contradicting evidence? Rate from 0.0 (very unlikely) to 1.0 (very likely).
2. Generate 1-3 potential counter-examples or scenarios where this claim might not hold.

Respond in JSON format:
{{
  "contradiction_score": <float 0-1>,
  "reasoning": "<brief reasoning>",
  "counter_examples": [
    {{"description": "<counter-example>", "category": "<boundary|domain|method|population|temporal>"}}
  ]
}}"""}
    ]
    raw = call_llm(messages)
    try:
        # Extract JSON from response
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        return json.loads(raw.strip())
    except (json.JSONDecodeError, IndexError):
        return {"contradiction_score": 0.5, "reasoning": "Parse error", "counter_examples": [], "raw": raw}


def structured_agent(claim: str) -> dict:
    """Strategy 2: Structured falsification using CheckList-inspired categories."""
    messages = [
        {"role": "system", "content": (
            "You are an expert scientific reviewer trained in systematic falsification. "
            "You use a structured framework inspired by software testing methodology "
            "(CheckList) to systematically probe scientific claims for potential failures."
        )},
        {"role": "user", "content": f"""Scientific claim: "{claim}"

Systematically evaluate this claim across these falsification dimensions:

1. **BOUNDARY CONDITIONS**: Would this claim hold at extreme values? (very small/large samples, rare populations, extreme dosages, etc.)
2. **DOMAIN TRANSFER**: Would this claim hold in different biological systems, species, or experimental contexts than originally tested?
3. **METHODOLOGICAL SENSITIVITY**: Would different measurement methods, statistical approaches, or experimental designs yield the same conclusion?
4. **POPULATION GENERALIZABILITY**: Would this claim hold across different demographics, genetic backgrounds, or environmental conditions?
5. **TEMPORAL VALIDITY**: Could this claim become invalid over time due to changing conditions, resistance, or adaptation?
6. **CONFOUNDING FACTORS**: Are there plausible confounders that could explain the observed effect without the claimed mechanism?

For each dimension, rate vulnerability (0.0 = robust, 1.0 = highly vulnerable).

Respond in JSON:
{{
  "overall_contradiction_score": <float 0-1, weighted average>,
  "dimension_scores": {{
    "boundary": <float>,
    "domain_transfer": <float>,
    "methodology": <float>,
    "population": <float>,
    "temporal": <float>,
    "confounding": <float>
  }},
  "reasoning": "<overall assessment>",
  "counter_examples": [
    {{"description": "<specific counter-example>", "category": "<dimension>", "confidence": <float>}}
  ]
}}"""}
    ]
    raw = call_llm(messages)
    try:
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        result = json.loads(raw.strip())
        # Normalize: use overall_contradiction_score as contradiction_score
        result["contradiction_score"] = result.get("overall_contradiction_score", 0.5)
        return result
    except (json.JSONDecodeError, IndexError):
        return {"contradiction_score": 0.5, "reasoning": "Parse error", "counter_examples": [], "raw": raw}


def evidence_grounded_agent(claim: str, abstracts: list[dict]) -> dict:
    """Strategy 3: Evidence-grounded — given abstracts, find contradicting evidence."""
    if not abstracts:
        # Fall back to structured agent if no abstracts available
        result = structured_agent(claim)
        result["strategy_note"] = "fallback_to_structured"
        return result

    abstracts_text = ""
    for i, a in enumerate(abstracts):
        abstracts_text += f"\n[Abstract {i+1}] Title: {a['title']}\n{a['abstract']}\n"

    messages = [
        {"role": "system", "content": (
            "You are an expert scientific reviewer. Given a claim and relevant abstracts, "
            "your job is to determine whether any of the abstracts contain evidence that "
            "CONTRADICTS the claim. Be precise — look for specific sentences that disagree "
            "with the claim."
        )},
        {"role": "user", "content": f"""Scientific claim: "{claim}"

Relevant abstracts:{abstracts_text}

Tasks:
1. Carefully read each abstract and identify any evidence that CONTRADICTS the claim.
2. Rate how likely the claim has contradicting evidence from 0.0 (no contradiction found) to 1.0 (strong contradiction found).
3. Quote the specific sentences that contradict the claim, if any.
4. Also generate potential counter-examples even beyond what the abstracts show.

Respond in JSON:
{{
  "contradiction_score": <float 0-1>,
  "evidence_found": <true/false>,
  "contradicting_evidence": [
    {{"abstract_index": <int>, "quote": "<exact quote>", "explanation": "<why it contradicts>"}}
  ],
  "reasoning": "<overall assessment>",
  "counter_examples": [
    {{"description": "<counter-example>", "category": "<boundary|domain|method|population|temporal|confounding>"}}
  ]
}}"""}
    ]
    raw = call_llm(messages, max_tokens=2000)
    try:
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        return json.loads(raw.strip())
    except (json.JSONDecodeError, IndexError):
        return {"contradiction_score": 0.5, "reasoning": "Parse error", "counter_examples": [], "raw": raw}


def evaluate_counter_example_quality(claim: str, counter_examples: list, ground_truth_label: str) -> dict:
    """Use LLM to judge the quality of generated counter-examples."""
    if not counter_examples:
        return {"relevance": 0, "specificity": 0, "validity": 0, "avg_quality": 0}

    ce_text = "\n".join(f"- {ce.get('description', str(ce))}" for ce in counter_examples[:5])

    messages = [
        {"role": "system", "content": (
            "You are a scientific reviewer evaluating the quality of counter-examples "
            "generated for a scientific claim. Rate each dimension from 0 to 10."
        )},
        {"role": "user", "content": f"""Claim: "{claim}"
Ground truth: This claim is known to be {"CONTRADICTED by evidence" if ground_truth_label == "CONTRADICT" else "SUPPORTED by evidence"}.

Generated counter-examples:
{ce_text}

Rate the counter-examples on:
1. **Relevance** (0-10): How relevant are the counter-examples to the specific claim?
2. **Specificity** (0-10): How specific and actionable are the counter-examples? (not vague)
3. **Validity** (0-10): How scientifically plausible are the counter-examples?

Respond in JSON: {{"relevance": <int>, "specificity": <int>, "validity": <int>}}"""}
    ]
    raw = call_llm(messages, max_tokens=300)
    try:
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        result = json.loads(raw.strip())
        result["avg_quality"] = (result.get("relevance", 0) + result.get("specificity", 0) + result.get("validity", 0)) / 3.0
        return result
    except (json.JSONDecodeError, IndexError):
        return {"relevance": 5, "specificity": 5, "validity": 5, "avg_quality": 5, "raw": raw}
