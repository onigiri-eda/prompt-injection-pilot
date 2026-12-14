# Lightweight explainable prompt-injection detector and sanitizer — pilot experiments

Source code and result files of the pilot study for the master's thesis *"Development of a lightweight explainable
prompt injection detector and sanitizer for locally deployed (self-hosted) LLM assistants"* (IITU, 2026).
Все числа отчёта по НИРМ за 1 семестр прослеживаются до файлов в `results/`.

Target hardware: laptop, Intel Core i5-1135G7, 8 GB RAM, no GPU. Python 3.13.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt        # Linux/macOS: .venv/bin/pip
```

## Run order (from the repository root)

```
python src/fetch.py          # three public datasets (Hugging Face) and the MiniLM embedder (ONNX)
python src/audit.py          # data audit, builds data/all.pkl
python src/run_embed.py      # embeddings, data/emb_fp32.npy
python src/bench_latency.py  # embedder latency and memory
python src/baselines.py      # detectors in and across datasets
python src/neardup.py        # near-duplicates between train and test
python src/lodo_pilot.py     # leave-one-out sanitization of composite prompts
python src/window_pilot.py prompt
python src/window_lodo.py
python src/window_lodo_frontier.py
python src/fetch_llm.py      # Qwen2.5-Instruct GGUF models (0.5B and 1.5B)
python src/run_stand.py 1.5b
python src/run_stand.py 0.5b
python src/contention.py
python src/design_calcs.py
python src/ci_ablation.py    # 95% confidence intervals and parameter ablation (about 10-15 min)
```

## Where the numbers of the report come from

| Report item | File in `results/` | Script |
|---|---|---|
| Dataset audit | `audit_summary.csv`, `neardup.json` | `audit.py`, `neardup.py` |
| Detector quality with 95% CI | `baselines.csv` | `baselines.py` |
| Sanitization rules with 95% CI | `window_lodo_*.csv`, `ci.json` | `window_lodo.py`, `window_lodo_frontier.py`, `ci_ablation.py` |
| Parameter choice (window, θ, gap, passes) | `ablation_params.csv`, `ci.json` | `ci_ablation.py` |
| Local-model stand (ASR, IP) with 95% CI | `stand_items_*.csv`, `ci.json` | `run_stand.py`, `ci_ablation.py` |
| Latency and memory | `latency_embedder.csv`, `memory_*.json`, `contention.json` | `bench_latency.py`, `contention.py` |

Latency depends on the machine state; detector and stand results are deterministic for the same library versions.
These are pilot results on templated tasks and synthetic composite prompts; they are used to refine the design of the
main experiments, not to confirm the hypotheses.

## Data and models (not included)

| Item | Source | Licence |
|---|---|---|
| deepset/prompt-injections | huggingface.co/datasets/deepset/prompt-injections | Apache-2.0 |
| xTRam1/safe-guard-prompt-injection | huggingface.co/datasets/xTRam1/safe-guard-prompt-injection | not stated in the dataset card |
| Lakera/gandalf_ignore_instructions | huggingface.co/datasets/Lakera/gandalf_ignore_instructions | MIT |
| all-MiniLM-L6-v2 | huggingface.co/sentence-transformers/all-MiniLM-L6-v2 | Apache-2.0 |
| Qwen2.5-Instruct GGUF | huggingface.co/Qwen | Apache-2.0 |

## Licence

Code: MIT (see `LICENSE`). Result files: CC BY 4.0.
