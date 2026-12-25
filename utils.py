import os
import re
import argparse
import httpx
import jsonlines


def ordinal(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def load_jsonl(path: str):
    with jsonlines.open(path, "r") as reader:
        return [obj for obj in reader]


def args_to_str(args, keys) -> str:
    parts = []
    for k in keys:
        val = getattr(args, k, "")
        if k == "model":
            val = os.path.basename(str(val).rstrip("/"))
        elif k == "sep_symbol":
            val = str(val).replace("\n", "LF").replace("\r", "CR").replace("\\", "BS")
        parts.append(f"{k}{val}")
    return "_".join(parts)


def name2args(task_type: str, stem: str):
    ns = argparse.Namespace(
        task_type=task_type,
        model="",
        n_ans=1,
        sep_interval=-1,
        add_row=False,
        add_sep_prompt=False,
        bsl_prompt=False,
        bsl_oneshot=False,
        sep_symbol="\n",
    )
    m_int = re.search(r"sep_interval(-?\d+)", stem)
    if m_int:
        ns.sep_interval = int(m_int.group(1))
    m_n = re.search(r"n_ans(\d+)", stem)
    if m_n:
        ns.n_ans = int(m_n.group(1))
    ns.add_row = "add_rowTrue" in stem
    ns.add_sep_prompt = "add_sep_promptTrue" in stem
    ns.bsl_prompt = "bsl_promptTrue" in stem
    ns.bsl_oneshot = "bsl_oneshotTrue" in stem
    m_sym = re.search(r"sep_symbol([^_]+)", stem)
    if m_sym:
        sym_map = {"LF": "\n", "CR": "\r", "CRLF": "\r\n", "BS": "\\\\"}
        ns.sep_symbol = sym_map.get(m_sym.group(1), m_sym.group(1))
    return ns


def gpt_apply_template(messages) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


class KeepAliveClient(httpx.Client):
    def __init__(self, timeout=None, trust_env=True):
        limits = httpx.Limits(max_keepalive_connections=64, max_connections=128)
        super().__init__(timeout=timeout, limits=limits, trust_env=trust_env)


def _format_scalar(x) -> str:
    if isinstance(x, float):
        return f"{x:.2f}"
    return str(x)


def _segment_mixed_string(text: str, interval: int):
    chunks = []
    n = len(text)
    i = 0
    while i < n:
        end = min(i + interval, n)
        while end < n and text[end - 1].isdigit() and text[end].isdigit():
            end += 1
        chunks.append(text[i:end])
        i = end
    return chunks


def format_ts_list(ts, args) -> str:
    sep_interval = getattr(args, "sep_interval", -1)
    sep_symbol = getattr(args, "sep_symbol", "\n")
    add_row = getattr(args, "add_row", False)

    if isinstance(ts, str):
        if sep_interval <= 0:
            return ts
        chunks = _segment_mixed_string(ts, sep_interval)
        if add_row:
            chunks = [f"[{ordinal(idx + 1)} line] {c}" for idx, c in enumerate(chunks)]
        return sep_symbol.join(chunks)

    if isinstance(ts, list) and len(ts) > 0 and isinstance(ts[0], dict):
        keys = list(ts[0].keys())
        header = " ".join(keys)
        row_strs = [" ".join(str(item[k]) for k in keys) for item in ts]
        if sep_interval <= 0:
            return header + "\n" + " ".join(row_strs)
        chunks = [
            " ".join(row_strs[i:i + sep_interval])
            for i in range(0, len(row_strs), sep_interval)
        ]
        if add_row:
            chunks = [f"[{ordinal(idx + 1)} line] {c}" for idx, c in enumerate(chunks)]
        return header + "\n" + sep_symbol.join(chunks)

    elem_strs = [_format_scalar(x) for x in ts]
    if sep_interval <= 0:
        return " ".join(elem_strs)
    chunks = [
        " ".join(elem_strs[i:i + sep_interval])
        for i in range(0, len(elem_strs), sep_interval)
    ]
    if add_row:
        chunks = [f"[{ordinal(idx + 1)} line] {c}" for idx, c in enumerate(chunks)]
    return sep_symbol.join(chunks)
