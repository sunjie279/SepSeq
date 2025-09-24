import re
import os
import pdb
import json
import argparse
import jsonlines
from transformers import AutoTokenizer
from infer import get_messages
from vertexai.preview import tokenization
from utils import name2args, gpt_apply_template
import csv

try:
    import tiktoken
except ImportError:
    tiktoken = None


def find_last_integer(s):
    # 匹配字符串中最后一个整数（可能包含前导负号）
    matches = re.findall(r'-?\d+', s)
    # pdb.set_trace()
    return matches[-1] if matches else None


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    # 如果没有找到右括号，就使用字符串的末尾
    if right_brace_idx is None:
        right_brace_idx = len(string)

    retval = string[idx:right_brace_idx + 1]
    return retval


def remove_boxed(s_in_box):
    left = "\\boxed{"
    try:
        assert s_in_box[:len(left)] == left
        assert s_in_box[-1] == "}"
        return s_in_box[len(left):-1]
    except:
        # 如果无法匹配，返回从 \boxed{ 之后的所有内容
        try:
            if s_in_box.startswith(left):
                return s_in_box[len(left):]
        except Exception as e:
            pass
        return None


def extract_boxed_answer(solution):
    if not solution:
        return None
    """Extract the answer from inside a LaTeX \\boxed{} command"""
    solution = last_boxed_only_string(solution)
    solution = remove_boxed(solution)
    return solution


def load_jsonl(path):
    # return json dataset
    with jsonlines.open(path, "r") as reader:
        dataset = [obj for obj in reader]
    return dataset


def select_data(dataset, left_length, right_length):
    rtn = []
    for item in dataset:
        if 'ts' not in item:
            item = item['original_item']

        if left_length < len(item["ts"]) <= right_length:
            if 'response0' not in item:
                item['response0'] = None
            rtn.append(item)

    return rtn


size_dict = {
    "S": (1, 2 ** 5),
    "M": (2 ** 5, 2 ** 7),
    "L": (2 ** 7, 2 ** 8),
    "XL": (2 ** 8, 2 ** 9),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eval outputs of LLMs.")
    parser.add_argument("--input_dir", type=str, default="outputs",
                        help="Path to the input JSONL file")
    parser.add_argument("--n_eval", type=int, default=1, help="Number of examples to evaluate")
    args = parser.parse_args()

    model_paths = {
        "Qwen3-30B-A3B-Instruct-2507": "Qwen3-30B-A3B-Instruct-2507",
        "Qwen3-30B-A3B-Thinking-2507": "Qwen3-30B-A3B-Thinking-2507",
        "Qwen3-0.6B": "Qwen3-0.6B",
        "Qwen3-1.7B": "Qwen3-1.7B",
        "Qwen3-4B": "Qwen3-4B",
        "Qwen3-8B": "Qwen3-8B",
        "Qwen3-14B": "Qwen3-14B",
    }

    # for model in ["Mistral", "Llama-4", "Qwen3-8B", "Qwen3-30B-A3B", "QwQ", "Qwen2.5", "gpt-4o", "gpt-4.1", "v3-0324", "r1-250528", "claude", "gemini"]:
    for model in model_paths.keys():
        for task_type in ["max_float", "min_float", "counting", "max_int", "min_int", "indexing"]:
        # for task_type in ["counting"]:
            print(f"\n{model} {task_type}")
            file_dir = os.path.join(args.input_dir, task_type)
            files = [f for f in os.listdir(file_dir) if os.path.isfile(os.path.join(file_dir, f))]
            files = [f for f in files if '_eg' not in f]
            files = [f for f in files if model in f]

            for file_ in files:
                print(f"{file_.split('.jsonl')[0]}")
                dataset = load_jsonl(os.path.join(file_dir, file_))
                try:
                    need_tokenizer = ("response0_len" not in dataset[0]) or (dataset[0]["response0_len"]==-1) or (dataset[0]["response0_len"]==dataset[1]["response0_len"])
                except:
                    os.remove(os.path.join(file_dir, file_))
                    print(f"{os.path.join(file_dir, file_)} is empty, delete!")
                    continue
                if not dataset[0]["response0"]:
                    os.remove(os.path.join(file_dir, file_))
                    print(f"{os.path.join(file_dir, file_)} has no response, delete!")
                    continue
                need_tokenizer = need_tokenizer or ("prompt0_len" not in dataset[0]) or (dataset[0]["prompt0_len"]==-1)
                tokenizer = None
                if need_tokenizer:
                    if model in model_paths:
                        tokenizer = AutoTokenizer.from_pretrained(model_paths[model])
                    elif model.startswith("gpt") and tiktoken:
                        assert model in ["gpt-4o", "gpt-4.1"]
                        tokenizer = tiktoken.encoding_for_model("gpt-4o")
                    elif model.startswith("gemini"):
                        tokenizer = tokenization.get_tokenizer_for_model("gemini-1.5-flash-001")
                modified = False
                sizes = ["S", "M", "L", "XL"]
                acc_dict = {"S": [], "M": [], "L": [], "XL": [], "all": []}
                eff_dict = {"S": [], "M": [], "L": [], "XL": [], "all": []}
                q_len_dict = {"S": [], "M": [], "L": [], "XL": [], "all": []}
                a_len_dict = {"S": [], "M": [], "L": [], "XL": [], "all": []}
                # Resolve params from filename once
                file_stem = file_.split('.json')[0]
                try:
                    args_cfg = name2args(task_type, file_stem)
                    sep_interval = args_cfg.sep_interval
                except Exception:
                    sep_interval = -1

                def extract_sep_symbol(stem: str) -> str:
                    # sep_symbol is the suffix after sep_promptTrue/False; default to \n
                    if 'sep_promptTrue' in stem:
                        rest = stem.split('sep_promptTrue', 1)[1]
                    elif 'sep_promptFalse' in stem:
                        rest = stem.split('sep_promptFalse', 1)[1]
                    else:
                        rest = ''
                    if rest.startswith('_'):
                        rest = rest[1:]
                    sym = rest if rest else '\\n'
                    # Normalize: ensure real newlines/carriage-returns are serialized as literals
                    sym = sym.replace('\n', r'\\n').replace('\r', r'\\r')
                    return sym

                sep_symbol_csv = extract_sep_symbol(file_stem)

                # Single CSV helper
                results_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'results'))
                os.makedirs(results_dir, exist_ok=True)
                csv_path = os.path.join(results_dir, 'eval_results.csv')
                def write_csv_row(model_name, task_name, size_label, eff_list, acc_list, q_list, a_list):
                    row = {
                        'model_name': model_name,
                        'task': task_name,
                        'size': size_label,
                        'sep_interval': sep_interval,
                        'sep_symbol': sep_symbol_csv,
                        'eff': sum(eff_list) / len(eff_list) if len(eff_list) else 0.0,
                        'acc': sum(acc_list) / len(acc_list) if len(acc_list) else 0.0,
                        'prompt_len': sum(q_list) / len(q_list) if len(q_list) else 0.0,
                        'response_len': sum(a_list) / len(a_list) if len(a_list) else 0.0,
                    }
                    file_exists = os.path.exists(csv_path)
                    with open(csv_path, 'a', newline='', encoding='utf-8') as fcsv:
                        writer = csv.DictWriter(fcsv, fieldnames=list(row.keys()))
                        if not file_exists:
                            writer.writeheader()
                        writer.writerow(row)
                # pdb.set_trace()
                for i, size in enumerate(sizes):
                    for idx in range(50 * i, 50 * (i + 1)):
                        item = dataset[idx]
                        answers = [find_last_integer(item[f"response{j}"]) for j in range(args.n_eval)]
                        for ans in answers:
                            eff_dict[size].append(int(ans != None))
                            acc_dict[size].append(int(ans == str(item["answer"])))
                            if 'response0_len' in item and item['response0_len'] > 0:
                                a_len_dict[size].append(item["response0_len"])
                            elif tokenizer and model.startswith('gemini'):
                                length = tokenizer.count_tokens(item["response0"]).total_tokens
                                a_len_dict[size].append(length)
                                dataset[idx]['response0_len'] = length
                                modified = True
                            elif tokenizer:
                                length = len(tokenizer.encode(item["response0"]))
                                a_len_dict[size].append(length)
                                dataset[idx]['response0_len'] = length
                                modified = True
                            else:
                                a_len_dict[size].append(-1)
                                modified = True
                            if 'prompt0_len' in item and item['prompt0_len'] > 0:
                                q_len_dict[size].append(item["prompt0_len"])
                            elif tokenizer:
                                messages = get_messages(item, name2args(task_type, file_.split('.json')[0]))
                                if 'gpt' in model:
                                    formatted_prompt = gpt_apply_template(messages)
                                    length = len(tokenizer.encode(item["response0"]))
                                else:
                                    formatted_prompt = tokenizer.apply_chat_template(
                                        messages,
                                        tokenize=False,
                                        add_generation_prompt=True
                                    )
                                    length = tokenizer(
                                        formatted_prompt,
                                        add_special_tokens=False,
                                        return_tensors="pt"
                                    ).input_ids.numel()
                                q_len_dict[size].append(length)
                                dataset[idx]['prompt0_len'] = length
                                modified = True
                            else:
                                a_len_dict[size].append(-1)
                                modified = True
                    # pdb.set_trace()
                    print(f"""{size} | eff: {sum(eff_dict[size])/len(eff_dict[size]):.2f} | acc: {sum(acc_dict[size])/len(acc_dict[size]):.2f} | prompt_len: {sum(q_len_dict[size])/len(q_len_dict[size]):.2f} | response_len: {sum(a_len_dict[size])/len(a_len_dict[size]):.2f}""")
                    # Write size-level CSV row
                    write_csv_row(model, task_type, size, eff_dict[size], acc_dict[size], q_len_dict[size], a_len_dict[size])
                    eff_dict["all"] += eff_dict[size]
                    acc_dict["all"] += acc_dict[size]
                    q_len_dict["all"] += q_len_dict[size]
                    a_len_dict["all"] += a_len_dict[size]
                try:
                    print(f"""Avg. | eff: {sum(eff_dict["all"]) / len(eff_dict["all"]):.2f} | acc: {sum(acc_dict["all"]) / len(acc_dict["all"]):.2f} | prompt_len: {sum(q_len_dict["all"]) / len(q_len_dict["all"]):.2f} | response_len: {sum(a_len_dict["all"]) / len(a_len_dict["all"]):.2f}""")
                    # Write average row
                    write_csv_row(model, task_type, 'avg', eff_dict['all'], acc_dict['all'], q_len_dict['all'], a_len_dict['all'])
                except:
                    pdb.set_trace()
                    print(f"""Avg. | eff: {eff_dict["all"]} | acc: {acc_dict["all"]} | prompt_len: {q_len_dict["all"]} | response_len: {a_len_dict["all"]}""")
                if modified:
                    with jsonlines.open(os.path.join(file_dir, file_), "w") as writer:
                        writer.write_all(dataset)

        for task_type in ["number_list", "stock", "weather", "mixed_number_string"]:
        # for task_type in []:
            print(f"\n{model} {task_type}")
            # file_dir = os.path.join(args.input_dir, task_type + "_list_of_dict")
            file_dir = os.path.join(args.input_dir, task_type)
            files = [f for f in os.listdir(file_dir) if os.path.isfile(os.path.join(file_dir, f))]
            files = [f for f in files if '_eg' not in f]
            files = [f for f in files if model in f]

            for file_ in files:
                print(f"{file_.split('.jsonl')[0]}")
                dataset = load_jsonl(os.path.join(file_dir, file_))
                try:
                    need_tokenizer = ("response0_len" not in dataset[0]) or (dataset[0]["response0_len"] == -1) or (
                                dataset[0]["response0_len"] == dataset[1]["response0_len"])
                except:
                    os.remove(os.path.join(file_dir, file_))
                    print(f"{os.path.join(file_dir, file_)} is empty, delete!")
                    continue
                if not dataset[0]["response0"]:
                    os.remove(os.path.join(file_dir, file_))
                    print(f"{os.path.join(file_dir, file_)} has no response, delete!")
                    continue
                need_tokenizer = need_tokenizer or ("prompt0_len" not in dataset[0]) or (dataset[0]["prompt0_len"] == -1)
                tokenizer = None
                if need_tokenizer:
                    if model in model_paths:
                        tokenizer = AutoTokenizer.from_pretrained(model_paths[model])
                    elif model.startswith("gpt") and tiktoken:
                        assert model in ["gpt-4o", "gpt-4.1"]
                        tokenizer = tiktoken.encoding_for_model("gpt-4o")
                modified = False

                acc_dict = {"all": []}
                eff_dict = {"all": []}
                q_len_dict = {"all": []}
                a_len_dict = {"all": []}
                # Resolve params from filename once
                file_stem = file_.split('.json')[0]
                try:
                    args_cfg = name2args(task_type, file_stem)
                    sep_interval = args_cfg.sep_interval
                except Exception:
                    sep_interval = -1

                def extract_sep_symbol(stem: str) -> str:
                    if 'sep_promptTrue' in stem:
                        rest = stem.split('sep_promptTrue', 1)[1]
                    elif 'sep_promptFalse' in stem:
                        rest = stem.split('sep_promptFalse', 1)[1]
                    else:
                        rest = ''
                    if rest.startswith('_'):
                        rest = rest[1:]
                    sym = rest if rest else '\\n'
                    sym = sym.replace('\n', r'\\n').replace('\r', r'\\r')
                    return sym

                sep_symbol_csv = extract_sep_symbol(file_stem)

                # Single CSV helper
                results_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'results'))
                os.makedirs(results_dir, exist_ok=True)
                csv_path = os.path.join(results_dir, 'eval_results.csv')
                def write_csv_row_avg(model_name, task_name, eff_list, acc_list, q_list, a_list):
                    row = {
                        'model_name': model_name,
                        'task': task_name,
                        'size': 'avg',
                        'sep_interval': sep_interval,
                        'sep_symbol': sep_symbol_csv,
                        'eff': sum(eff_list) / len(eff_list) if len(eff_list) else 0.0,
                        'acc': sum(acc_list) / len(acc_list) if len(acc_list) else 0.0,
                        'prompt_len': sum(q_list) / len(q_list) if len(q_list) else 0.0,
                        'response_len': sum(a_list) / len(a_list) if len(a_list) else 0.0,
                    }
                    file_exists = os.path.exists(csv_path)
                    with open(csv_path, 'a', newline='', encoding='utf-8') as fcsv:
                        writer = csv.DictWriter(fcsv, fieldnames=list(row.keys()))
                        if not file_exists:
                            writer.writeheader()
                        writer.writerow(row)

                for idx, item in enumerate(dataset):
                    answers = [extract_boxed_answer(item[f"response{i}"]) for i in range(args.n_eval)]
                    for ans in answers:
                        if ans == None:
                            eff_dict['all'].append(0)
                            acc_dict['all'].append(0)
                        else:
                            eff_dict['all'].append(1)
                            if task_type != 'ts_exam':
                                acc_dict['all'].append(int(ans == str(item["answer"])))
                            else: # for ts_exam
                                acc_dict['all'].append(int(str(item["answer"]).lower() in ans.lower()))

                        if 'response0_len' in item and item['response0_len'] > 0:
                            a_len_dict['all'].append(item["response0_len"])
                        elif tokenizer:
                            length = len(tokenizer.encode(item["response0"]))
                            a_len_dict['all'].append(length)
                            dataset[idx]['response0_len'] = length
                            modified = True
                        else:
                            a_len_dict['all'].append(-1)
                            modified = True

                        if 'prompt0_len' in item and item['prompt0_len'] > 0:
                            q_len_dict['all'].append(item["prompt0_len"])
                        elif tokenizer:
                            messages = get_messages(item, name2args(task_type, file_.split('.json')[0]))
                            if 'gpt' in model:
                                formatted_prompt = gpt_apply_template(messages)
                                length = len(tokenizer.encode(item["response0"]))
                            else:
                                formatted_prompt = tokenizer.apply_chat_template(
                                    messages,
                                    tokenize=False,
                                    add_generation_prompt=True
                                )
                                length = tokenizer(
                                    formatted_prompt,
                                    add_special_tokens=False,
                                    return_tensors="pt"
                                ).input_ids.numel()
                            q_len_dict['all'].append(length)
                            dataset[idx]['prompt0_len'] = length
                            modified = True
                        else:
                            a_len_dict['all'].append(-1)
                            modified = True

                try:
                    print(f"""Avg. | eff: {sum(eff_dict["all"]) / len(eff_dict["all"]):.2f} | acc: {sum(acc_dict["all"]) / len(acc_dict["all"]):.2f} | prompt_len: {sum(q_len_dict["all"]) / len(q_len_dict["all"]):.2f} | response_len: {sum(a_len_dict["all"]) / len(a_len_dict["all"]):.2f}""")
                    # Write average row
                    write_csv_row_avg(model, task_type, eff_dict['all'], acc_dict['all'], q_len_dict['all'], a_len_dict['all'])
                except:
                    print(f"""Avg. | eff: {eff_dict["all"]} | acc: {acc_dict["all"]} | prompt_len: {q_len_dict["all"]} | response_len: {a_len_dict["all"]}""")
                if modified:
                    with jsonlines.open(os.path.join(file_dir, file_), "w") as writer:
                        writer.write_all(dataset)