# Reproducibility Logs

> **Note:** These logs are **re-reproduced logs** generated with this released codebase across **8 core benchmark tasks** (`counting`, `indexing`, `max_float`, `max_int`, `min_float`, `min_int`, `mixed_number_string`, `number_list`; 200 samples/task; 96 task-runs; 19,200 total generations) together with the Fig. 2 attention analysis on 5 open-weights Qwen3 models (`vllm 0.19.0`, `torch 2.10.0+cu129`, `transformers 5.5.3`, 8× NVIDIA H20, `temperature=0.6`, `top_p=0.95`, `max_gen=10000`, `seed=42`). Due to software/hardware environment differences, stochastic decoding, and the 8-task subset, **exact numbers differ from the 10-task paper tables**, while all key conclusions—method ranking, scaling inflection, response-length reduction, and separator attention behavior—match the paper.

## Contents

- `eval_results.csv`: Per-task and per-length-bucket (S/M/L/XL) metrics for all 96 runs
- `summary.json`: Aggregated 8-task averages per model and method
- `extract_eval_stdout.log`: Direct stdout from `extract-eval.py` over the 8 tasks
- `fig2_attention_summary.json` & `fig2_attention_repro_qwen3_8b.png`: 10-trial attention sink and cross-segment suppression verification on `Qwen3-8B` (100% layers/heads show higher separator attention, 2.73×; 94.4% layers show cross-segment attention suppression, -17.8%)
- `infer_logs_sanitized/`: Path-sanitized inference stdout logs (`<WORK_DIR>` / `<HOST>` placeholders only; zero metric lines altered)
- `SHA256SUMS.txt`: Checksums for all files in this directory
- `RAW_OUTPUTS_SHA256.txt`: Checksums for the 96 raw 200-sample `.jsonl` generation files

## Coverage Notes

1. **Included open-weights runs**: Covers `Qwen3-8B` (all 4 methods: Vanilla, CoT, ICL, SepSeq $k=16$), the `Qwen3-0.6B/1.7B/4B/8B/14B` scaling curve (Vanilla vs. SepSeq $k=16$), and Fig. 2 attention verification across the 8 tasks above.
2. **Additional models and tasks**: Other open-weights checkpoints or OpenAI-compatible API models evaluated in the paper, as well as the remaining datasets in `dataset/`, can be run directly via `infer.py` and `extract-eval.py` by configuring `--model`, `--base_url`, and `--api_key`.
3. **Sanitization**: Only absolute filesystem paths and local host IPs were replaced in `infer_logs_sanitized/`. All numerical logs, counts, and metrics remain unaltered.
