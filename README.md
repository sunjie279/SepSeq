# SepSeq

This repository contains the anonymous code for the ICLR 2026 submission "Attention Localization Through Separator Tokens: Unlocking Long Numerical Sequence Processing in LLMs". The `/dataset` directory contains sample data.

## Installation & Dependencies
It is recommended to use Python 3.9+ and a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Key dependencies (see `requirements.txt` for the full list):
- openai, httpx, tqdm, jsonlines
- transformers, torch (for tokenization and length counting)
- tiktoken (optional, GPT token counting)
- google-cloud-aiplatform (optional, Gemini/Vertex tokenization utilities)

## Usage
1) Generate model responses (fill in the API key or local server `base_url/port` in `infer.py` first):

```bash
python infer.py \
  --model Qwen3-30B-A3B-Instruct-2507 \
  --data_dir dataset \
  --task_type max_int \
  --n_ans 1
```

Common optional flags:
- `--sep_interval`: segmentation interval (default `-1` means no extra segmentation)
- `--add_row`: prepend a line number to each row
- `--add_sep_prompt`: add a prompt instruction to display data in segments
- `--concurrency`: number of concurrent API requests (e.g., 8–16)

2) Extract and evaluate:

```bash
python extract-eval.py --input_dir outputs
```

The script extracts answers from outputs and computes metrics (answer rate, accuracy, input length, and output length). It also aggregates results (e.g., CSV) under `results/`.

## Directory Overview
- `dataset/`: example datasets (`.jsonl`)
- `infer.py`: concurrent API querying to generate responses
- `extract-eval.py`: extraction and evaluation
- `prompt.py`: prompt templates

## Notes
- If you use a local OpenAI-compatible server, set the correct `base_url` and `port` in `infer.py`, or modify it to read environment variables (e.g., `OPENAI_API_KEY`, `OPENAI_BASE_URL`).
- If you only need length statistics without actual inference, you can stub the API calls to speed up debugging.  