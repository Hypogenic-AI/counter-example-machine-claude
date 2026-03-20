# Downloaded Datasets

This directory contains datasets for the Counter Example Machine research project.
Data files are NOT committed to git due to size. Follow the download instructions below.

## Dataset 1: SciFact (Scientific Claim Verification)

### Overview
- **Source**: Allen AI - https://github.com/allenai/scifact
- **Size**: 809 train claims, 300 dev, 300 test + 5,183 corpus abstracts
- **Format**: JSONL
- **Task**: Scientific claim verification (SUPPORT/CONTRADICT)
- **License**: CC BY-NC 2.0

### Download Instructions

```bash
# Direct download from S3
wget https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -O datasets/scifact/data.tar.gz
tar xzf datasets/scifact/data.tar.gz -C datasets/scifact/
rm datasets/scifact/data.tar.gz
```

### Loading
```python
import json
claims = [json.loads(l) for l in open("datasets/scifact/data/claims_train.jsonl")]
corpus = [json.loads(l) for l in open("datasets/scifact/data/corpus.jsonl")]
```

### Relevance
Contains expert-annotated scientific claims with evidence labels. Directly usable for testing whether an agent can find counter-evidence to scientific claims. Claims labeled CONTRADICT are natural counter-examples.

---

## Dataset 2: Adversarial NLI (ANLI)

### Overview
- **Source**: Facebook Research - https://github.com/facebookresearch/anli
- **HuggingFace**: `facebook/anli`
- **Size**: R1: 16,946 train / R2: 45,460 / R3: 100,459
- **Format**: HuggingFace Dataset
- **Task**: Natural language inference (entailment/neutral/contradiction)
- **Splits**: 3 rounds of increasing difficulty

### Download Instructions

```python
from datasets import load_dataset
ds = load_dataset("facebook/anli")
ds.save_to_disk("datasets/anli/data")
```

### Loading
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/anli/data")
```

### Relevance
Adversarially constructed examples where humans wrote hypotheses specifically to fool models. R3 is the hardest round. Provides a template for how counter-examples to model predictions can be systematically generated.

---

## Dataset 3: DiscoveryBench

### Overview
- **Source**: Allen AI - https://github.com/allenai/discoverybench
- **HuggingFace**: `allenai/discoverybench`
- **Size**: 25 train + 239 test tasks across 6 domains
- **Format**: HuggingFace Dataset
- **Task**: Data-driven hypothesis discovery
- **Domains**: sociology, biology, humanities, economics, engineering, meta-science

### Download Instructions

```python
from datasets import load_dataset
ds = load_dataset("allenai/discoverybench")
ds.save_to_disk("datasets/discoverybench/data")
```

### Loading
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/discoverybench/data")
```

### Relevance
Used by POPPER as one of its evaluation benchmarks. Contains real-world hypotheses grounded in peer-reviewed research with associated datasets. Ideal for testing hypothesis falsification agents.

---

## Notes
- SciFact data is downloaded locally; ANLI and DiscoveryBench use HuggingFace datasets library
- All large data files excluded from git via .gitignore
- See samples.json files in each dataset directory for example records
