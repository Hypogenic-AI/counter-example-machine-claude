# Cloned Repositories

## Repo 1: POPPER
- **URL**: https://github.com/snap-stanford/POPPER
- **Purpose**: Agentic framework for automated hypothesis validation via sequential falsification
- **Location**: `code/popper/`
- **Key files**:
  - `popper/` - Main package (install via `pip install popper_agent`)
  - `benchmark_scripts/` - Scripts to reproduce paper benchmarks
  - `demo.ipynb` - Jupyter demo notebook
- **Installation**: `pip install -r requirements.txt` (requires Python 3.10+, API keys for Claude/GPT)
- **How it relates**: Most directly relevant codebase. Implements the falsification paradigm with LLM agents. Could be adapted or extended for counter-example generation against research paper claims.
- **Key capabilities**:
  - Validates free-form natural language hypotheses
  - Designs and executes falsification experiments using LLM agents
  - Sequential e-value framework for Type-I error control
  - Works with custom datasets (CSV/pkl format)
  - Supports multiple LLM backends (Claude, GPT, Llama, local models)

## Repo 2: AI-Scientist
- **URL**: https://github.com/SakanaAI/AI-Scientist
- **Purpose**: Fully automated scientific discovery system
- **Location**: `code/ai-scientist/`
- **Key files**:
  - `ai_scientist/` - Core module
  - `templates/` - Experiment templates
  - `launch_scientist.py` - Main entry point
- **How it relates**: Generates scientific hypotheses and experiments. The counter-example machine could serve as a verification layer for claims produced by systems like this.

## Repo 3: CheckList
- **URL**: https://github.com/marcotcr/checklist
- **Purpose**: Behavioral testing of NLP models
- **Location**: `code/checklist/`
- **Key files**:
  - `checklist/` - Main package
  - `notebooks/` - Tutorial notebooks
- **How it relates**: Provides templates and methodology for systematic test generation. The MFT/INV/DIR test types are analogous to counter-example strategies.

## Repo 4: ANLI
- **URL**: https://github.com/facebookresearch/anli
- **Purpose**: Adversarial Natural Language Inference benchmark
- **Location**: `code/anli/`
- **Key files**:
  - `src/` - Baseline model code
  - `build_data/` - Data preparation scripts
- **How it relates**: Demonstrates human-in-the-loop adversarial example generation methodology. The iterative approach (finding what fools models, then using that to train better models) is relevant.
