"""Prepare SciFact dataset for counter-example machine experiments."""

import json
import random
from pathlib import Path

SCIFACT_DIR = Path("datasets/scifact/data")


def load_corpus():
    """Load SciFact corpus as dict: doc_id -> {title, abstract_sentences}."""
    corpus = {}
    with open(SCIFACT_DIR / "corpus.jsonl") as f:
        for line in f:
            doc = json.loads(line)
            corpus[doc["doc_id"]] = {
                "title": doc["title"],
                "abstract": doc["abstract"],  # list of sentences
            }
    return corpus


def load_claims(split="dev"):
    """Load SciFact claims. Returns list of claim dicts with label info."""
    claims = []
    with open(SCIFACT_DIR / f"claims_{split}.jsonl") as f:
        for line in f:
            c = json.loads(line)
            # Determine if claim has any CONTRADICT evidence
            has_contradict = False
            has_support = False
            contradict_docs = {}
            support_docs = {}
            for doc_id_str, evidences in c.get("evidence", {}).items():
                doc_id = int(doc_id_str)
                for ev in evidences:
                    if ev["label"] == "CONTRADICT":
                        has_contradict = True
                        if doc_id not in contradict_docs:
                            contradict_docs[doc_id] = []
                        contradict_docs[doc_id].append(ev["sentences"])
                    elif ev["label"] == "SUPPORT":
                        has_support = True
                        if doc_id not in support_docs:
                            support_docs[doc_id] = []
                        support_docs[doc_id].append(ev["sentences"])

            claims.append({
                "id": c["id"],
                "claim": c["claim"],
                "has_contradict": has_contradict,
                "has_support": has_support,
                "has_evidence": bool(c.get("evidence")),
                "contradict_docs": contradict_docs,
                "support_docs": support_docs,
                "cited_doc_ids": c.get("cited_doc_ids", []),
            })
    return claims


def build_evaluation_set(claims, corpus, max_claims=100, seed=42):
    """Build balanced evaluation set with claims that have evidence.

    Returns list of dicts with claim, label, evidence text, etc.
    """
    random.seed(seed)

    # Only keep claims that have evidence (either SUPPORT or CONTRADICT)
    with_evidence = [c for c in claims if c["has_evidence"]]

    contradict_claims = [c for c in with_evidence if c["has_contradict"]]
    support_only = [c for c in with_evidence if c["has_support"] and not c["has_contradict"]]

    # Balance the set
    n_each = min(len(contradict_claims), len(support_only), max_claims // 2)
    sampled_contradict = random.sample(contradict_claims, n_each)
    sampled_support = random.sample(support_only, n_each)

    eval_set = []
    for c in sampled_contradict + sampled_support:
        # Get evidence text
        evidence_texts = []
        for doc_id, sent_lists in c["contradict_docs"].items():
            if doc_id in corpus:
                doc = corpus[doc_id]
                for sents in sent_lists:
                    text = " ".join(doc["abstract"][s] for s in sents if s < len(doc["abstract"]))
                    evidence_texts.append({"doc_id": doc_id, "title": doc["title"], "text": text, "label": "CONTRADICT"})

        for doc_id, sent_lists in c["support_docs"].items():
            if doc_id in corpus:
                doc = corpus[doc_id]
                for sents in sent_lists:
                    text = " ".join(doc["abstract"][s] for s in sents if s < len(doc["abstract"]))
                    evidence_texts.append({"doc_id": doc_id, "title": doc["title"], "text": text, "label": "SUPPORT"})

        # Get candidate abstracts (cited docs)
        candidate_abstracts = []
        for doc_id in c["cited_doc_ids"]:
            if doc_id in corpus:
                doc = corpus[doc_id]
                candidate_abstracts.append({
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "abstract": " ".join(doc["abstract"]),
                })

        eval_set.append({
            "id": c["id"],
            "claim": c["claim"],
            "has_contradict": c["has_contradict"],
            "ground_truth_label": "CONTRADICT" if c["has_contradict"] else "SUPPORT",
            "evidence_texts": evidence_texts,
            "candidate_abstracts": candidate_abstracts,
        })

    random.shuffle(eval_set)
    return eval_set


if __name__ == "__main__":
    corpus = load_corpus()
    claims = load_claims("dev")
    print(f"Loaded {len(corpus)} documents, {len(claims)} dev claims")

    with_ev = [c for c in claims if c["has_evidence"]]
    contradict = [c for c in claims if c["has_contradict"]]
    support = [c for c in claims if c["has_support"] and not c["has_contradict"]]
    no_ev = [c for c in claims if not c["has_evidence"]]
    print(f"  With evidence: {len(with_ev)}")
    print(f"  CONTRADICT: {len(contradict)}")
    print(f"  SUPPORT only: {len(support)}")
    print(f"  No evidence: {len(no_ev)}")

    eval_set = build_evaluation_set(claims, corpus)
    print(f"\nEvaluation set: {len(eval_set)} claims")
    print(f"  CONTRADICT: {sum(1 for e in eval_set if e['has_contradict'])}")
    print(f"  SUPPORT: {sum(1 for e in eval_set if not e['has_contradict'])}")

    # Save evaluation set
    with open("results/eval_set.json", "w") as f:
        json.dump(eval_set, f, indent=2)
    print("Saved to results/eval_set.json")
