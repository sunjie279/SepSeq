# SepSeq

Official code, datasets, and reproducibility logs for the ACL 2026 paper:
**"SepSeq: A Training-Free Framework for Long Numerical Sequence Processing in LLMs"** ([arXiv:2604.07737](https://arxiv.org/abs/2604.07737)).

## Installation

Python 3.9+ is recommended:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### 1. Run Inference

Start any OpenAI-compatible server (e.g., vLLM on `http://127.0.0.1:8000/v1`), or export `OPENAI_BASE_URL` and `OPENAI_API_KEY`:

```bash
# Vanilla baseline
python infer.py \
  --model Qwen3-8B \
  --data_dir dataset \
  --output_dir outputs \
  --task_type counting \
  --base_url http://127.0.0.1:8000/v1 \
  --sep_interval -1

# SepSeq (k=16, default in main experiments)
python infer.py \
  --model Qwen3-8B \
  --data_dir dataset \
  --output_dir outputs \
  --task_type counting \
  --base_url http://127.0.0.1:8000/v1 \
  --sep_interval 16
```

Optional baseline flags:
- `--bsl_prompt`: Chain-of-Thought (CoT) prompting baseline
- `--bsl_oneshot`: One-shot In-Context Learning (ICL) baseline
- `--sep_symbol`: Separator symbol (default `"\n"`)
- `--add_row`: Prefix each segment line with its 1-based ordinal line number
- `--add_sep_prompt`: Add explicit segmentation instruction to the prompt
- `--concurrency`: Concurrent worker threads (default `32`)

### 2. Extract Answers and Evaluate

```bash
python extract-eval.py --input_dir outputs --results_dir results
```

This outputs per-task and aggregated metrics (`answer_rate`, `accuracy`, `prompt_len`, `response_len`) to `results/eval_results.csv` and `results/summary.json`.

## Reproducibility Logs

> **Important Note on Re-Reproduced Logs:** Because the original historical run logs were no longer archived on disk, the logs in [`repro_logs/`](repro_logs/README.md) are **re-reproduced logs (`Reproduced-Local`)** freshly generated with this released codebase on 5 local open-weights Qwen3 models across 8 core benchmark tasks (6 synthetic tasks + `number-string` + `number-list`; 96 runs / 19,200 samples; 8× NVIDIA H20, `vllm 0.19.0`, `temperature=0.6`, `seed=42`). Due to inference-engine/environment differences, stochastic decoding, and the 8-task log subset (excluding `stock`/`weather` whose original table-serialization script was not archived), **individual numerical values differ from the 10-task averages reported in the paper**, while all core findings—ranking (`CoT/ICL < Vanilla << SepSeq`), model-scale inflection (`4B` → `14B`), response-length reduction, and separator attention sink behavior—are consistently reproduced.

### Summary of Reproduced Results (`Qwen3-8B`, 8 tasks / 1,600 samples per method)

| Method | Reproduced Acc (8 tasks) | Reproduced AR (8 tasks) | Avg. Response Tokens |
|---|---:|---:|---:|
| Vanilla | 54.12% | 90.69% | 6,473.2 |
| CoT | 44.81% | 91.38% | 7,159.4 |
| ICL | 47.75% | 91.56% | 7,156.6 |
| **SepSeq (k=16)** | **74.44% (+37.5% rel)** | **91.50%** | **5,666.0 (-12.5%)** |

### Summary of Reproduced Scaling Curve (Fig. 3(C), 8 tasks / 1,600 samples each)

| Model | Vanilla Acc | SepSeq (k=16) Acc | Delta Acc | Vanilla → SepSeq Response Tokens |
|---|---:|---:|---:|---|
| Qwen3-0.6B | 18.38% | 18.75% | +0.37 pp | 6,655.8 → 4,807.8 (-27.8%) |
| Qwen3-1.7B | 31.19% | 29.88% | -1.31 pp | 7,088.6 → 5,596.0 (-21.1%) |
| Qwen3-4B | 52.94% | **70.56%** | **+17.62 pp** | 6,349.5 → 5,425.7 (-14.5%) |
| Qwen3-8B | 54.12% | **74.44%** | **+20.32 pp** | 6,473.2 → 5,666.0 (-12.5%) |
| Qwen3-14B | 63.44% | **85.38%** | **+21.94 pp** | 5,518.7 → 4,352.9 (-21.1%) |

## Repository Structure

- `dataset/`: 10 benchmark datasets (6 synthetic + 4 real-world, 200 samples each)
- `infer.py`: Concurrent OpenAI-compatible inference runner
- `extract-eval.py`: Answer extraction and metric aggregation script
- `prompt.py`: System, CoT, and one-shot prompt templates
- `utils.py`: Sequence formatting, segmentation, and file utilities
- `repro_logs/`: Sanitized re-reproduced logs, summary CSV/JSON, attention verification, and SHA256 checksums
