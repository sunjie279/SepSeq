import os
import sys
import json
import time
import random
import logging
import argparse
import jsonlines
from tqdm import tqdm
from httpx import Timeout
from openai import OpenAI, NOT_GIVEN
from concurrent.futures import ThreadPoolExecutor, as_completed
from prompt import PROMPT, COT_PROMPT, ONE_SHOT_PROMPT
from utils import (
    ordinal,
    load_jsonl,
    args_to_str,
    format_ts_list,
    KeepAliveClient,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def get_messages_syn(item, args):
    prompt = PROMPT["syn"][item["task_type"]]
    if args.bsl_prompt:
        prompt += COT_PROMPT["syn"]
    if args.add_sep_prompt:
        prompt += (
            f"Display the time series data in segments of {args.sep_interval} "
            f"data points per line for readability, the last line may less than {args.sep_interval} numbers. "
        )
    if args.add_row:
        prompt += (
            f"Each line is prefixed with its line number (starting from 1, e.g., `[{ordinal(1)} line]') "
            "to clearly distinguish the line index from the data. "
        )

    ts = format_ts_list(item["ts"], args)
    user_prompt = f"{prompt}\nThe series is:\n{ts}"
    if args.bsl_oneshot:
        user_prompt += f"\n{ONE_SHOT_PROMPT[item['task_type']]}"

    return [
        {"role": "system", "content": PROMPT["syn"]["system"]},
        {"role": "user", "content": user_prompt},
    ]


def get_messages_num_bench(item, args):
    prompt = item["question"] + "\n"
    if args.bsl_prompt:
        prompt += COT_PROMPT["num_bench"]
    if args.add_sep_prompt:
        if args.task_type == "mixed_number_string":
            prompt += "Display the time series data in segments of less data points per line for readability. "
        else:
            prompt += (
                f"Display the time series data in segments of {args.sep_interval} "
                f"data points per line for readability, the last line may less than {args.sep_interval} numbers. "
            )
    if args.add_row:
        prompt += (
            f"Each line is prefixed with its line number (starting from 1, e.g., `[{ordinal(1)} line]') "
            "to clearly distinguish the line index from the data. "
        )

    ts = format_ts_list(item["struct_data"], args)
    user_prompt = f"{prompt}\nThe series is given below:\n{ts}"
    if args.bsl_oneshot and args.task_type in ONE_SHOT_PROMPT:
        user_prompt += f"\n{ONE_SHOT_PROMPT[args.task_type]}"

    return [
        {"role": "system", "content": item["sys_prompt"]},
        {"role": "user", "content": user_prompt},
    ]


def get_messages(item, args):
    if args.task_type in ["counting", "max_int", "max_float", "min_int", "min_float", "indexing"]:
        return get_messages_syn(item, args)
    return get_messages_num_bench(item, args)


def query_openai_compatible(
    model,
    messages,
    base_url,
    api_key,
    max_gen=10000,
    n=1,
    temperature=0.6,
    seed=42,
    timeout_s=7200,
):
    is_local = ("localhost" in base_url) or ("127.0.0.1" in base_url)
    http_client = KeepAliveClient(timeout=Timeout(timeout_s), trust_env=not is_local)
    client = OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)
    try:
        response = client.chat.completions.create(
            model=model,
            n=n,
            messages=messages,
            stream=False,
            temperature=temperature,
            top_p=0.95,
            seed=seed,
            max_tokens=max_gen if max_gen > 0 else NOT_GIVEN,
        )
        rtn = [choice.message.content or "" for choice in response.choices]
        prompt_toks = response.usage.prompt_tokens if response.usage else -1
        comp_toks = response.usage.completion_tokens if response.usage else -1
        q_lens = [prompt_toks] * len(rtn)
        a_lens = [comp_toks / max(len(rtn), 1)] * len(rtn)
        return rtn, q_lens, a_lens
    finally:
        http_client.close()


def process_single_item(args, idx, item):
    max_retries, retry_delay = 10, 3
    retry_count = 0
    item = item.copy()
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or f"http://127.0.0.1:{args.port}/v1"
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    messages = get_messages(item, args)

    while retry_count <= max_retries:
        try:
            responses, q_lens, a_lens = query_openai_compatible(
                model=args.model,
                messages=messages,
                base_url=base_url,
                api_key=api_key,
                max_gen=args.max_gen,
                n=args.n_ans,
                temperature=args.temperature,
                seed=args.seed,
            )
            for i in range(len(responses)):
                item[f"prompt{i}_len"] = q_lens[i]
                item[f"response{i}"] = responses[i]
                item[f"response{i}_len"] = a_lens[i]
            return idx, item
        except Exception as e:
            retry_count += 1
            if retry_count <= max_retries:
                wait_time = retry_delay * retry_count * random.uniform(0.5, 1.5)
                logger.warning(f"Retry #{retry_count} for item {idx}: {e}. Waiting {wait_time:.1f}s")
                time.sleep(wait_time)
            else:
                logger.error(f"Failed item {idx} after {max_retries} retries: {e}")
                for i in range(args.n_ans):
                    item[f"prompt{i}_len"] = -1
                    item[f"response{i}"] = ""
                    item[f"response{i}_len"] = -1
                return idx, item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SepSeq inference using an OpenAI-compatible API server.")
    parser.add_argument("--model", type=str, default="Qwen3-8B")
    parser.add_argument("--n_ans", type=int, default=1)
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--task_type", type=str, default="max_int")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--base_url", type=str, default="")
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--max_gen", type=int, default=10000)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sep_symbol", type=str, default="\n")
    parser.add_argument("--sep_interval", type=int, default=-1)
    parser.add_argument("--add_row", action="store_true")
    parser.add_argument("--add_sep_prompt", action="store_true")
    parser.add_argument("--bsl_prompt", action="store_true")
    parser.add_argument("--bsl_oneshot", action="store_true")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()

    input_path = os.path.join(args.data_dir, f"{args.task_type}.jsonl")
    name_str = args_to_str(
        args,
        [
            "model",
            "n_ans",
            "sep_interval",
            "add_row",
            "add_sep_prompt",
            "bsl_prompt",
            "bsl_oneshot",
        ],
    )
    if args.sep_symbol != "\n":
        name_str += "_" + args_to_str(args, ["sep_symbol"])

    task_out_dir = os.path.join(args.output_dir, args.task_type)
    os.makedirs(task_out_dir, exist_ok=True)
    output_path = os.path.join(task_out_dir, f"{name_str}.jsonl")
    output_eg_path = os.path.join(task_out_dir, f"{name_str}_eg.json")

    if os.path.exists(output_path):
        dataset = load_jsonl(output_path)
        logger.info(f"Loaded {len(dataset)} items from {output_path}")
        task_queue = [
            (args, idx, item)
            for idx, item in enumerate(dataset)
            if not item.get("response0")
        ]
    else:
        dataset = load_jsonl(input_path)
        logger.info(f"Loaded {len(dataset)} items from {input_path}")
        task_queue = [(args, idx, item) for idx, item in enumerate(dataset)]

    if dataset:
        example_item = dataset[0].copy()
        example_item["messages"] = get_messages(example_item, args)
        with open(output_eg_path, "w", encoding="utf-8") as f:
            json.dump(example_item, f, ensure_ascii=False, indent=2)

    if not task_queue:
        logger.info(f"Output {output_path} already complete. Exiting.")
        sys.exit(0)

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_single_item, *task): task[1] for task in task_queue}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"{args.model}:{args.task_type}"):
            idx, result_item = future.result()
            dataset[idx] = result_item

    with jsonlines.open(output_path, "w") as writer:
        writer.write_all([item for item in dataset if item is not None])

    logger.info(f"Saved {len(dataset)} items to {output_path}")
