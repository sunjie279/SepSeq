# 此版本添加了计算 input token 的计算

import os
import sys
import pdb
import json
import time
import random
import logging
import argparse
import jsonlines
from tqdm import tqdm
from httpx import Timeout
from utils import gpt_apply_template
from openai import OpenAI, NOT_GIVEN
from vertexai.preview import tokenization
from prompt import PROMPT, COT_PROMPT, ONE_SHOT_PROMPT
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import ordinal, load_jsonl, args_to_str, format_ts_list, KeepAliveClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_messages_syn(item, args):
    prompt = PROMPT['syn'][item['task_type']]
    if args.bsl_prompt:
        prompt += COT_PROMPT['syn']
    if args.add_sep_prompt:
        prompt += f"Display the time series data in segments of {args.sep_interval} data points per line for readability, the last line may less than {args.sep_interval} numbers. "
    if args.add_row:
        prompt += f"Each line is prefixed with its line number (starting from 1, e.g., `[{ordinal(1)} line]') to clearly distinguish the line index from the data. "
    
    ts = format_ts_list(item["ts"], args)
    user_prompt = f"{prompt}\nThe series is:\n{ts}"
    if args.bsl_oneshot:
        user_prompt += f"\n{ONE_SHOT_PROMPT[item['task_type']]}"
    
    return [
        {"role": "system", "content": PROMPT['syn']["system"]},
        {"role": "user", "content": user_prompt}
    ]


def get_messages_num_bench(item, args):
    prompt = item["question"] + '\n'
    if args.add_sep_prompt:
        if args.task_type == 'mixed_number_string':
            prompt += "Display the time series data in segments of less data points per line for readability. "
        else:
            prompt += f"Display the time series data in segments of {args.sep_interval} data points per line for readability, the last line may less than {args.sep_interval} numbers. "
    if args.add_row:
        prompt += f"Each line is prefixed with its line number (starting from 1, e.g., `[{ordinal(1)} line]') to clearly distinguish the line index from the data. "
    
    ts = format_ts_list(item["struct_data"], args)
    user_prompt = f"{prompt}\nThe series is given below:\n{ts}"

    if args.bsl_prompt:
        prompt += COT_PROMPT['num_bench']
    return [
        {"role": "system", "content": item["sys_prompt"]},
        {"role": "user", "content": user_prompt}
    ]

def get_messages(item, args):
    if args.task_type in ['counting', 'max_int', 'max_float', 'min_int', 'min_float', 'indexing']:
        return get_messages_syn(item, args)
    else:
        return get_messages_num_bench(item, args)


def query_local(model, messages, max_gen=10000, n=1, temperature=0.6, port=8000):
    client = OpenAI(
        api_key="",
        base_url=f"http://localhost:{port}/v1",
    )
    response = client.chat.completions.create(
        model=model,
        n=n,
        messages=messages,
        stream=False,
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_gen if max_gen > 0 else NOT_GIVEN
    )
    rtn = [choice.message.content for choice in response.choices]
    q_lens = [response.usage.prompt_tokens / len(rtn)] * len(rtn)
    a_lens = [response.usage.completion_tokens / len(rtn)] * len(rtn)
    return rtn, q_lens, a_lens


def query_claude(model, messages, max_gen=10000, n=1, temperature=0.6, port=8800, idx="N/A"):
    api_key, base_url = "claude-api-key", "claude-endpoint"
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    rtn, q_lens, a_lens = [], [], []
    max_retries, retry_delay = 100, 3
    
    for i in range(n):
        retry_count = 0
        success = False
        while not success and retry_count <= max_retries:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                    temperature=temperature,
                    top_p=0.95,
                    max_tokens=max_gen,
                )
                rtn.append(response.choices[0].message.content)
                q_lens.append(response.usage.prompt_tokens)
                a_lens.append(response.usage.completion_tokens)
                success = True
            except Exception as e:
                retry_count += 1
                if retry_count <= max_retries:
                    backoff = retry_delay * (retry_count - 1)
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = backoff * jitter
                    logger.warning(f"Retry #{retry_count} for item {idx} (response #{i}): {e}. Waiting {wait_time:.1f}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Permanently failed after {max_retries} retries for item {idx}: {e}")
                    rtn.append(f"Error: {str(e)}")  # Return error message
                    success = True  # Stop retrying for this response
    return rtn, q_lens, a_lens


def query_gemini(model, messages, max_gen=10000, n=1, temperature=0.6, port=8800, idx="N/A"):
    api_key, base_url = "gemini_api_key", "gemini_endpoint"
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    rtn, q_lens, a_lens = [], [], []
    max_retries, retry_delay = 100, 3
    
    for i in range(n):
        retry_count = 0
        success = False
        while not success and retry_count <= max_retries:
            try:
                if retry_count < 0:
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        stream=False,
                        temperature=temperature,
                        top_p=0.95,
                        max_tokens=max_gen,
                    )
                    rtn.append(response.choices[0].message.content)
                    q_lens.append(response.usage.prompt_tokens)
                    a_lens.append(response.usage.completion_tokens)
                    success = True
                else:
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        stream=True,
                        temperature=temperature,
                        top_p=0.95,
                        max_tokens=max_gen,
                    )
                    full_content = ""
                    for chunk in response:
                        # 检查是否有新内容
                        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                            content_chunk = chunk.choices[0].delta.content
                            # print(content_chunk, end='', flush=True)  # 实时输出内容到控制台
                            full_content += content_chunk
                    rtn.append(full_content)
                    tokenizer = tokenization.get_tokenizer_for_model("gemini-1.5-flash-001")
                    q_lens.append(tokenizer.count_tokens(gpt_apply_template(messages)).total_tokens)
                    a_lens.append(tokenizer.count_tokens(full_content).total_tokens)
                    success = True
            except Exception as e:
                retry_count += 1
                if retry_count <= max_retries:
                    backoff = retry_delay * (retry_count - 1)
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = backoff * jitter
                    logger.warning(f"Retry #{retry_count} for item {idx} (response #{i}): {e}. Waiting {wait_time:.1f}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Permanently failed after {max_retries} retries for item {idx}: {e}")
                    rtn.append(f"Error: {str(e)}")  # Return error message
                    success = True  # Stop retrying for this response
    return rtn, q_lens, a_lens


def query_deepseek_r1(model, messages, max_gen=15000, n=1, temperature=0.6, port=8800, idx="N/A"):
    api_key, base_url = "deepseek_r1_api_key", "deepseek_r1_endpoint"
    http_client = KeepAliveClient(timeout=Timeout(7200))
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=http_client
    )
    rtn, q_lens, a_lens = [], [], []
    max_retries, retry_delay = 100, 3

    for i in range(n):
        retry_count = 0
        success = False
        while not success and retry_count <= max_retries:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                    temperature=temperature,
                    top_p=0.95,
                    max_tokens=max_gen,
                )
                rtn.append(response.choices[0].message.content)
                q_lens.append(response.usage.prompt_tokens)
                a_lens.append(response.usage.completion_tokens)
                success = True
            except Exception as e:
                retry_count += 1
                if retry_count <= max_retries:
                    backoff = retry_delay * (retry_count - 1)
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = backoff * jitter
                    logger.warning(
                        f"Retry #{retry_count} for item {idx} (response #{i}): {e}. Waiting {wait_time:.1f}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Permanently failed after {max_retries} retries for item {idx}: {e}")
                    rtn.append(f"Error: {str(e)}")  # Return error message
                    success = True  # Stop retrying for this response
    return rtn, q_lens, a_lens


def query_deepseek_v3(model, messages, max_gen=10000, n=1, temperature=0.6, port=8800, idx="N/A"):
    api_key, base_url = "deepseek_v3_api_key", "deepseek_v3_endpoint"
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    rtn, q_lens, a_lens = [], [], []
    max_retries, retry_delay = 100, 3
    
    for i in range(n):
        retry_count = 0
        success = False
        while not success and retry_count <= max_retries:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                    temperature=temperature,
                    top_p=0.95,
                    max_tokens=max_gen,
                )
                rtn.append(response.choices[0].message.content)
                q_lens.append(response.usage.prompt_tokens)
                a_lens.append(response.usage.completion_tokens)
                success = True
            except Exception as e:
                retry_count += 1
                if retry_count <= max_retries:
                    backoff = retry_delay * (retry_count - 1)
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = backoff * jitter
                    logger.warning(f"Retry #{retry_count} for item {idx} (response #{i}): {e}. Waiting {wait_time:.1f}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Permanently failed after {max_retries} retries for item {idx}: {e}")
                    rtn.append(f"Error: {str(e)}")  # Return error message
                    success = True  # Stop retrying for this response
    return rtn, q_lens, a_lens


def query_gpt(model, messages, max_gen=10000, n=1, temperature=0.6, port=8800, idx="N/A"):
    client = OpenAI(
        api_key="gpt_api_key",
        base_url="gpt_endpoint",
    )
    rtn, q_lens, a_lens = [], [], []
    max_retries, retry_delay = 100, 3
    
    for i in range(n):
        retry_count = 0
        success = False
        while not success and retry_count <= max_retries:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                    temperature=temperature,
                    top_p=0.95,
                    max_tokens=max_gen,
                )
                rtn.append(response.choices[0].message.content)
                q_lens.append(response.usage.prompt_tokens)
                a_lens.append(response.usage.completion_tokens)
                success = True
            except Exception as e:
                retry_count += 1
                if retry_count <= max_retries:
                    backoff = retry_delay * (retry_count - 1)
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = backoff * jitter
                    logger.warning(f"Retry #{retry_count} for item {idx} (response #{i}): {e}. Waiting {wait_time:.1f}s before retry...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Permanently failed after {max_retries} retries for item {idx}: {e}")
                    rtn.append(f"Error: {str(e)}")  # Return error message
                    success = True  # Stop retrying for this response
    return rtn, q_lens, a_lens


def process_single_item(args, idx, item):
    """Process a single item with retries and error handling"""
    # If available, return prompt_token_usages and complete_token_usage, else -1
    max_retries, retry_delay = 100, 5
    retry_count = 0
    success = False
    item = item.copy()  # Work on a copy
    
    while not success and retry_count <= max_retries:
        try:
            model_name = args.model.lower()
            if 'deepseek-v3' in model_name:
                responses, q_lens, a_lens = query_deepseek_v3(
                    args.model,
                    get_messages(item, args), 
                    max_gen=10000,
                    n=args.n_ans,
                    temperature=0.6,
                    idx=idx
                )
            elif 'deepseek-r1' in model_name:
                responses, q_lens, a_lens = query_deepseek_r1(
                    args.model,
                    get_messages(item, args), 
                    max_gen=15000,
                    n=args.n_ans,
                    temperature=0.6,
                    idx=idx
                )
            elif 'qwen3-235b-a22b' in model_name:
                responses, q_lens, a_lens = query_Qwen3_235B_A22B(
                    args.model, 
                    get_messages(item, args), 
                    max_gen=10000, 
                    n=args.n_ans, 
                    temperature=0.6,
                    idx=idx
                )
            elif 'gemini' in model_name:
                responses, q_lens, a_lens = query_gemini(
                    args.model, 
                    get_messages(item, args), 
                    max_gen=10000, 
                    n=args.n_ans, 
                    temperature=0.6,
                    idx=idx
                )
            elif 'claude' in model_name:
                responses, q_lens, a_lens = query_claude(
                    args.model, 
                    get_messages(item, args), 
                    max_gen=10000, 
                    n=args.n_ans, 
                    temperature=0.6,
                    idx=idx
                )
            elif 'gpt' in model_name:
                responses, q_lens, a_lens = query_gpt(
                    args.model, 
                    get_messages(item, args), 
                    max_gen=10000, 
                    n=args.n_ans, 
                    temperature=0.6,
                    idx=idx
                )
            else:
                responses, q_lens, a_lens = query_local(
                    args.model, 
                    get_messages(item, args), 
                    max_gen=10000,
                    n=args.n_ans,
                    temperature=0.6,
                    port=args.port
                )
            for i in range(len(responses)):
                item[f'prompt{i}_len'] = q_lens[i]
                item[f'response{i}'] = responses[i]
                item[f'response{i}_len'] = a_lens[i]
            success = True

        except Exception as e:
            retry_count += 1
            if retry_count <= max_retries:
                backoff = retry_delay * (retry_count - 1)
                jitter = random.uniform(0.5, 1.5)
                wait_time = backoff * jitter
                logger.warning(f"Retry #{retry_count} for item {idx}: {e}. Waiting {wait_time:.1f}s before retry...")
                time.sleep(wait_time)
            else:
                logger.error(f"Failed to process item {idx} after {max_retries} retries: {e}")
                success = True
    
    return idx, item

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process time series data using OpenAI API concurrently.")
    parser.add_argument("--model", type=str, default="Qwen3-30B-A3B-Instruct-2507",
                        help="Model for generating responses")
    parser.add_argument("--n_ans", type=int, default=1,
                        help="Number of responses per item")
    parser.add_argument("--data_dir", type=str, default="dataset",
                        help="Input JSONL file directory")
    parser.add_argument("--task_type", type=str, default="max_int")
    parser.add_argument("--port", type=int, default=8001,
                        help="Port for local OpenAI API server")
    parser.add_argument("--oneshot", action='store_true')
    parser.add_argument("--sep_symbol", type=str, default="\n")
    parser.add_argument("--sep_interval", type=int, default=-1)
    parser.add_argument("--add_row", action='store_true')
    parser.add_argument("--add_sep_prompt", action='store_true')
    parser.add_argument("--bsl_prompt", action='store_true')
    parser.add_argument("--bsl_oneshot", action='store_true')
    parser.add_argument("--concurrency", type=int, default=16,
                        help="Number of concurrent API requests (suggest 8-16)")
    args = parser.parse_args()

    # Configure paths
    input_path = f"{args.data_dir}/{args.task_type}.jsonl"
    name_str = args_to_str(args, ['model', 'n_ans', 'sep_interval', 'add_row', 'add_sep_prompt'])

    for i in range(1):
        output_dir = f"outputs{i}/{args.task_type}"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        print(f"output_dir: {output_dir}")
        output_path = f"{output_dir}/{name_str}.jsonl"
        output_eg_path = f"{output_dir}/{name_str}_eg.jsonl"

        if os.path.exists(output_path):
            dataset = load_jsonl(output_path)
            logger.info(f"Loaded {len(dataset)} items from {output_path}")
            # Create thread-safe task queue
            task_queue = [(args, idx, item) for idx, item in enumerate(dataset) if not dataset[idx]['response0']]
        else:
            dataset = load_jsonl(input_path)
            logger.info(f"Loaded {len(dataset)} items from {input_path}")
            # Create thread-safe task queue
            task_queue = [(args, idx, item) for idx, item in enumerate(dataset)]

        # Save example with messages
        if dataset:
            example_item = dataset[0].copy()
            example_item["messages"] = get_messages(example_item, args)            
            with open(output_eg_path, 'w', encoding='utf-8') as f:
                json.dump(example_item, f, ensure_ascii=False, indent=4)
        

        if not task_queue:
            print(f"Output file {output_path} already exists with all responses. Exiting...")
            sys.exit(0)

        result_buffer = [None] * len(task_queue)
        processed_count = 0
        
        # Process with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            # Submit all tasks
            futures = {executor.submit(process_single_item, *task): task[1] for task in task_queue}
            
            # Process completed tasks with progress bar
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing items"):
                idx, result_item = future.result()
                dataset[idx] = result_item
                processed_count += 1
                
                # Periodic save every 200 items
                # if processed_count % 200 == 0:
                #     with jsonlines.open(output_path, "w") as writer:
                #         valid_items = [item for item in result_buffer if item is not None]
                #         writer.write_all(valid_items)
                #     logger.info(f"Intermediate save: {processed_count}/{len(dataset)} items completed")
        
        # Final save
        with jsonlines.open(output_path, "w") as writer:
            writer.write_all([item for item in dataset if item is not None])
        
        logger.info(f"Processing completed. Results saved to {output_path}")

