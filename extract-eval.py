import re
import os
import csv
import json
import argparse
import jsonlines
from utils import name2args

SYN_TASKS = ["counting", "indexing", "max_float", "max_int", "min_float", "min_int"]
REAL_TASKS = ["mixed_number_string", "number_list", "stock", "weather"]
SIZES = ["S", "M", "L", "XL"]


def find_last_integer(s):
    if not s:
        return None
    matches = re.findall(r"-?\d+", s)
    return matches[-1] if matches else None


def last_boxed_only_string(string):
    if not string:
        return None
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
    if right_brace_idx is None:
        right_brace_idx = len(string) - 1
    return string[idx:right_brace_idx + 1]


def remove_boxed(s_in_box):
    if not s_in_box:
        return None
    for left in ("\\boxed{", "\\fbox{"):
        if s_in_box.startswith(left):
            inner = s_in_box[len(left):]
            if inner.endswith("}"):
                inner = inner[:-1]
            return inner.strip()
    return None


def extract_boxed_answer(solution):
    if not solution:
        return None
    boxed = last_boxed_only_string(solution)
    ans = remove_boxed(boxed)
    if ans is not None:
        while ans.startswith("{") and ans.endswith("}"):
            ans = ans[1:-1].strip()
    return ans


def extract_syn_answer(solution):
    boxed = extract_boxed_answer(solution)
    if boxed is not None:
        m = find_last_integer(boxed)
        if m is not None:
            return m
    return find_last_integer(solution)


def extract_real_answer(solution, task_type):
    ans = extract_boxed_answer(solution)
    if ans is None:
        return None
    if task_type == "mixed_number_string":
        m = find_last_integer(ans)
        return m if m is not None else ans.strip()
    m_opt = re.match(r"^\s*([A-Za-z])(?:\b|[\)\.:])", ans)
    if m_opt:
        return m_opt.group(1).upper()
    return ans.strip()


def load_jsonl(path):
    with jsonlines.open(path, "r") as reader:
        return [obj for obj in reader]


def parse_model_and_method(stem):
    m_mod = re.match(r"model(.+?)_n_ans\d+", stem)
    model_name = m_mod.group(1) if m_mod else stem
    cfg = name2args("", stem)
    if cfg.sep_interval > 0:
        method = f"SepSeq_k{cfg.sep_interval}"
    elif cfg.bsl_oneshot:
        method = "ICL"
    elif cfg.bsl_prompt:
        method = "CoT"
    else:
        method = "Vanilla"
    return model_name, method, cfg


def evaluate_file(file_path, task_type, n_eval=1):
    dataset = load_jsonl(file_path)
    stem = os.path.basename(file_path).rsplit(".jsonl", 1)[0]
    model_name, method, cfg = parse_model_and_method(stem)
    rows_out = []

    if task_type in SYN_TASKS:
        all_eff, all_acc, all_q, all_a = [], [], [], []
        chunk = len(dataset) // 4 if len(dataset) >= 4 else len(dataset)
        for i, size in enumerate(SIZES):
            eff_l, acc_l, q_l, a_l = [], [], [], []
            sub = dataset[i * chunk:(i + 1) * chunk] if chunk > 0 else []
            for item in sub:
                for j in range(n_eval):
                    resp = item.get(f"response{j}", "")
                    ans = extract_syn_answer(resp)
                    eff_l.append(int(ans is not None))
                    acc_l.append(int(ans == str(item["answer"])))
                    q_l.append(item.get(f"prompt{j}_len", -1))
                    a_l.append(item.get(f"response{j}_len", -1))
            rows_out.append(
                {
                    "model": model_name,
                    "method": method,
                    "task": task_type,
                    "size": size,
                    "sep_interval": cfg.sep_interval,
                    "n_samples": len(eff_l),
                    "answer_rate": round(100.0 * sum(eff_l) / max(len(eff_l), 1), 2),
                    "accuracy": round(100.0 * sum(acc_l) / max(len(acc_l), 1), 2),
                    "prompt_len": round(sum(q_l) / max(len(q_l), 1), 2),
                    "response_len": round(sum(a_l) / max(len(a_l), 1), 2),
                }
            )
            all_eff.extend(eff_l)
            all_acc.extend(acc_l)
            all_q.extend(q_l)
            all_a.extend(a_l)
        rows_out.append(
            {
                "model": model_name,
                "method": method,
                "task": task_type,
                "size": "avg",
                "sep_interval": cfg.sep_interval,
                "n_samples": len(all_eff),
                "answer_rate": round(100.0 * sum(all_eff) / max(len(all_eff), 1), 2),
                "accuracy": round(100.0 * sum(all_acc) / max(len(all_acc), 1), 2),
                "prompt_len": round(sum(all_q) / max(len(all_q), 1), 2),
                "response_len": round(sum(all_a) / max(len(all_a), 1), 2),
            }
        )
    else:
        eff_l, acc_l, q_l, a_l = [], [], [], []
        for item in dataset:
            for j in range(n_eval):
                resp = item.get(f"response{j}", "")
                ans = extract_real_answer(resp, task_type)
                eff_l.append(int(ans is not None))
                acc_l.append(int(ans is not None and ans.upper() == str(item["answer"]).strip().upper()))
                q_l.append(item.get(f"prompt{j}_len", -1))
                a_l.append(item.get(f"response{j}_len", -1))
        rows_out.append(
            {
                "model": model_name,
                "method": method,
                "task": task_type,
                "size": "avg",
                "sep_interval": cfg.sep_interval,
                "n_samples": len(eff_l),
                "answer_rate": round(100.0 * sum(eff_l) / max(len(eff_l), 1), 2),
                "accuracy": round(100.0 * sum(acc_l) / max(len(acc_l), 1), 2),
                "prompt_len": round(sum(q_l) / max(len(q_l), 1), 2),
                "response_len": round(sum(a_l) / max(len(a_l), 1), 2),
            }
        )
    return rows_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract answers and evaluate SepSeq outputs.")
    parser.add_argument("--input_dir", type=str, default="outputs")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--n_eval", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    all_rows = []
    for task_type in SYN_TASKS + REAL_TASKS:
        task_dir = os.path.join(args.input_dir, task_type)
        if not os.path.isdir(task_dir):
            continue
        files = sorted(
            f for f in os.listdir(task_dir)
            if f.endswith(".jsonl") and "_eg" not in f
        )
        for fname in files:
            fpath = os.path.join(task_dir, fname)
            rows = evaluate_file(fpath, task_type, n_eval=args.n_eval)
            all_rows.extend(rows)
            avg_row = [r for r in rows if r["size"] == "avg"][0]
            print(
                f"{avg_row['model']:16s} | {avg_row['method']:12s} | {task_type:20s} | "
                f"AR: {avg_row['answer_rate']:6.2f}% | Acc: {avg_row['accuracy']:6.2f}% | "
                f"P_len: {avg_row['prompt_len']:7.1f} | R_len: {avg_row['response_len']:7.1f}"
            )

    csv_path = os.path.join(args.results_dir, "eval_results.csv")
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary = {}
    for r in all_rows:
        if r["size"] != "avg":
            continue
        key = (r["model"], r["method"])
        summary.setdefault(key, []).append(r)

    summary_rows = []
    print("\n=== AGGREGATED SUMMARY ACROSS TASKS ===")
    for (model, method), items in sorted(summary.items()):
        n_tasks = len(items)
        avg_ar = round(sum(x["answer_rate"] for x in items) / n_tasks, 2)
        avg_acc = round(sum(x["accuracy"] for x in items) / n_tasks, 2)
        avg_q = round(sum(x["prompt_len"] for x in items) / n_tasks, 1)
        avg_a = round(sum(x["response_len"] for x in items) / n_tasks, 1)
        row = {
            "model": model,
            "method": method,
            "n_tasks": n_tasks,
            "avg_answer_rate": avg_ar,
            "avg_accuracy": avg_acc,
            "avg_prompt_len": avg_q,
            "avg_response_len": avg_a,
        }
        summary_rows.append(row)
        print(
            f"{model:16s} | {method:12s} | tasks={n_tasks:2d} | "
            f"AR={avg_ar:6.2f}% | Acc={avg_acc:6.2f}% | P_len={avg_q:7.1f} | R_len={avg_a:7.1f}"
        )

    with open(os.path.join(args.results_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
