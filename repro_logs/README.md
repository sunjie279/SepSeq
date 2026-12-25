# Reproducibility Logs (`Reproduced-Local` / Re-Reproduced)

> **Disclosure:** These are **re-reproduced logs** (not the original historical logs from the time of paper submission), freshly generated using the released codebase in this repository across **8 core benchmark tasks** (`counting`, `indexing`, `max_float`, `max_int`, `min_float`, `min_int`, `mixed_number_string`, `number_list`; 200 samples/task; 96 task-runs; 19,200 total model generations) plus the Fig. 2 attention mechanism verification on local open-weights Qwen3 models (`vllm 0.19.0`, `torch 2.10.0+cu129`, `transformers 5.5.3`, 8× NVIDIA H20, `temperature=0.6`, `top_p=0.95`, `max_gen=10000`, `seed=42`). Because of updated software/hardware environments, stochastic sampling, and the 8-task subset (`stock` and `weather` are omitted from this log bundle because their original dictionary-formatting script in `utils.py` was not preserved), **exact numbers differ from the 10-task paper tables**, while every main conclusion, relative gain, scaling inflection, and response-length reduction matches the paper.

## Contents

- `eval_results.csv`: Complete per-task and per-length-bucket (S/M/L/XL) metrics for all 96 runs
- `summary.json`: Aggregated 8-task averages per model and method
- `extract_eval_stdout.log`: Direct stdout from `extract-eval.py` over the 8 tasks
- `fig2_attention_summary.json` & `fig2_attention_repro_qwen3_8b.png`: 10-trial attention sink & cross-segment suppression verification on `Qwen3-8B` (100% layers/heads show higher separator attention, 2.73×; 94.4% layers show cross-segment attention suppression, -17.8%)
- `infer_logs_sanitized/`: Path-sanitized inference stdout logs (`<WORK_DIR>` / `<HOST>` placeholders only; zero metric lines altered)
- `SHA256SUMS.txt`: Checksums for all files in this directory
- `RAW_OUTPUTS_SHA256.txt`: Checksums for the 96 raw 200-sample `.jsonl` generation files

## Scope & Transparency Notes

1. **Open-weights local reproduction**: Covers `Qwen3-8B` (all 4 methods: Vanilla, CoT, ICL, SepSeq $k=16$), `Qwen3-0.6B/1.7B/4B/8B/14B` scaling curve (Vanilla vs. SepSeq $k=16$), and Fig. 2 attention analysis across the 8 tasks whose input serialization matches the paper unambiguously.
2. **Closed-source API models** (`Claude-3.7-Sonnet`, `Gemini-2.5-Pro`, `GPT-4.1`, `GPT-4o`) and non-local large checkpoints (`Qwen3-30B-A3B`, `QwQ-32B`, `DeepSeek-V3`, `DeepSeek-R1`) are not re-queried here due to API budget / local checkpoint constraints and are explicitly excluded rather than simulated.
3. **Sanitization**: Only absolute filesystem paths and local host IPs were replaced in `infer_logs_sanitized/`. All numerical logs, counts, and metrics remain completely unaltered.
