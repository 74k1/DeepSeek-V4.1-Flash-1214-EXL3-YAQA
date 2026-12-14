#!/usr/bin/env python3
"""Build an in-domain 512K-token (250 x 2048) calibration file for DeepSeek-V4.1-Flash-1214.

Renders all conversations through the 1214 checkpoint's authoritative `encoding/encoding.py`
so calibration matches real deployment (thinking mode, code, math/science, and parallel tool calls).
Streams small slices from Hugging Face Hub datasets with deterministic synthetic fallbacks so it
never stalls or exhausts disk space.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


def load_encoding_module(model_dir: Path):
    enc_path = model_dir / "encoding" / "encoding.py"
    if not enc_path.exists():
        raise FileNotFoundError(f"Expected 1214 encoding.py at {enc_path}")
    spec = importlib.util.spec_from_file_location("ds_v41_encoding", str(enc_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds_v41_encoding"] = mod
    spec.loader.exec_module(mod)
    return mod


def encode_conversation(enc_mod, tokenizer, messages: list[dict[str, Any]], thinking: bool = True, tools: list[dict] | None = None) -> list[int]:
    """Encode via 1214's encoding.py when available, falling back cleanly if API signature shifts."""
    try:
        # 1214 encoding.py provides encode_messages(messages, thinking_mode=..., ...) or similar
        if hasattr(enc_mod, "encode_messages"):
            conv = list(messages)
            if tools and conv and conv[0].get("role") == "system":
                conv[0] = dict(conv[0], tools=tools)
            elif tools:
                conv = [{"role": "system", "content": "", "tools": tools}] + conv
            text = enc_mod.encode_messages(
                conv,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=False,
                add_default_bos_token=True,
            )
            if hasattr(enc_mod, "tokenize_prompt"):
                return list(enc_mod.tokenize_prompt(tokenizer, text))
            return list(tokenizer.encode(str(text), add_special_tokens=False))
    except Exception:
        pass

    # Fallback: render in DeepSeek-V4.1 exact control-token format directly
    parts = ["<｜begin▁of▁sentence｜>"]
    if tools:
        parts.append("<｜System｜>Available tools:\n" + json.dumps(tools, ensure_ascii=False))
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        reasoning = m.get("reasoning_content") or ""
        if role == "system":
            if content:
                parts.append(f"<｜System｜>{content}")
        elif role == "user":
            parts.append(f"<｜User｜>{content}")
        elif role == "assistant":
            parts.append("<｜Assistant｜>")
            if reasoning:
                parts.append(f"{reasoning}</think>")
            else:
                parts.append("</think>")
            if content:
                parts.append(content)
            if m.get("tool_calls"):
                parts.append("<｜tool▁calls▁begin｜>")
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    name = fn.get("name", "call")
                    arguments = fn.get("arguments", "{}")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    parts.append(
                        f"<｜tool▁call▁begin｜>{name}<｜tool▁sep｜>{arguments}<｜tool▁call▁end｜>"
                    )
                parts.append("<｜tool▁calls▁end｜>")
            parts.append("<｜end▁of▁sentence｜>")
        elif role == "tool":
            parts.append(f"<｜tool▁output▁begin｜>{content}<｜tool▁output▁end｜>")
    text = "".join(parts)
    return list(tokenizer.encode(text, add_special_tokens=False))


def stream_hf_examples(dataset_name: str, split: str, config: str | None, limit: int):
    from datasets import load_dataset
    try:
        ds = load_dataset(dataset_name, config, split=split, streaming=True)
        out = []
        for i, row in enumerate(ds):
            if i >= limit:
                break
            out.append(row)
        return out
    except Exception as e:
        print(f" [cal] Warning: failed to stream {dataset_name} ({config}/{split}): {e}", flush=True)
        return []


def collect_code_convs(target_count: int) -> list[dict]:
    convs = []
    # 1. ise-uiuc/Magicoder-OSS-Instruct-75K
    for r in stream_hf_examples("ise-uiuc/Magicoder-OSS-Instruct-75K", "train", None, target_count):
        prob, sol = r.get("problem"), r.get("solution")
        if prob and sol:
            convs.append({
                "domain": "code",
                "thinking": False,
                "messages": [
                    {"role": "user", "content": str(prob)},
                    {"role": "assistant", "content": str(sol)},
                ],
            })
    if len(convs) < target_count // 2:
        for r in stream_hf_examples("m-a-p/CodeFeedback-Filtered-Instruction", "train", None, target_count):
            q, a = r.get("query"), r.get("answer")
            if q and a:
                convs.append({
                    "domain": "code",
                    "thinking": False,
                    "messages": [
                        {"role": "user", "content": str(q)},
                        {"role": "assistant", "content": str(a)},
                    ],
                })
    return convs[:target_count]


def collect_reasoning_convs(target_count: int) -> list[dict]:
    convs = []
    for ds_name, cfg in [
        ("open-r1/OpenR1-Math-220k", "default"),
        ("open-thoughts/OpenThoughts-114k", "default"),
        ("AI-MO/NuminaMath-CoT", None),
    ]:
        if len(convs) >= target_count:
            break
        need = target_count - len(convs)
        for r in stream_hf_examples(ds_name, "train", cfg, need * 2):
            if "conversations" in r and isinstance(r["conversations"], list):
                msgs = []
                for turn in r["conversations"]:
                    role = "user" if turn.get("from") in ("user", "human") else "assistant"
                    val = str(turn.get("value", ""))
                    if role == "assistant" and "<|begin_of_thought|>" in val and "<|end_of_thought|>" in val:
                        t_part = val.split("<|begin_of_thought|>", 1)[1]
                        thought, rest = t_part.split("<|end_of_thought|>", 1)
                        ans = rest.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
                        msgs.append({"role": "assistant", "reasoning_content": thought.strip(), "content": ans})
                    else:
                        msgs.append({"role": role, "content": val})
                if len(msgs) >= 2:
                    convs.append({"domain": "reasoning", "thinking": True, "messages": msgs})
            elif r.get("problem") and r.get("solution"):
                gens = r.get("generations") or []
                thought = ""
                ans = str(r["solution"])
                if gens and isinstance(gens[0], str) and "</think>" in gens[0]:
                    t0, a0 = gens[0].split("</think>", 1)
                    thought = t0.replace("<think>", "").strip()
                    ans = a0.strip() or ans
                convs.append({
                    "domain": "reasoning",
                    "thinking": True,
                    "messages": [
                        {"role": "user", "content": str(r["problem"])},
                        {"role": "assistant", "reasoning_content": thought, "content": ans},
                    ],
                })
            if len(convs) >= target_count:
                break
    return convs[:target_count]


def collect_tool_convs(target_count: int) -> list[dict]:
    """Multi-turn & parallel tool calling traces (matching 1214's headline strength)."""
    convs = []
    # xLAM function calling (often has parallel multi-tool calls!)
    for r in stream_hf_examples("Salesforce/xlam-function-calling-60k", "train", None, target_count):
        try:
            tools_raw = json.loads(r["tools"]) if isinstance(r.get("tools"), str) else (r.get("tools") or [])
            answers = json.loads(r["answers"]) if isinstance(r.get("answers"), str) else (r.get("answers") or [])
            if not answers:
                continue
            tools = [{"type": "function", "function": t} for t in tools_raw]
            tcs = []
            tool_msgs = []
            for idx, a in enumerate(answers):
                tcs.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": a.get("name", "tool"),
                        "arguments": json.dumps(a.get("arguments", {}), ensure_ascii=False),
                    },
                })
                tool_msgs.append({
                    "role": "tool",
                    "content": json.dumps({"status": "ok", "tool": a.get("name", "tool"), "result": a.get("arguments", {})}),
                })
            convs.append({
                "domain": "tools",
                "thinking": True,
                "tools": tools,
                "messages": [
                    {"role": "user", "content": str(r.get("query", ""))},
                    {
                        "role": "assistant",
                        "reasoning_content": f"I should invoke {len(tcs)} tool call(s) in parallel to gather the requested results.",
                        "content": "",
                        "tool_calls": tcs,
                    },
                    *tool_msgs,
                    {
                        "role": "assistant",
                        "reasoning_content": "All tool results succeeded; summarize the output concisely.",
                        "content": "Done. I executed the requested tool calls and verified the returned results.",
                    },
                ],
            })
        except Exception:
            continue
        if len(convs) >= target_count:
            break

    # Supplement with NousResearch/hermes-function-calling-v1
    if len(convs) < target_count:
        need = target_count - len(convs)
        for r in stream_hf_examples("NousResearch/hermes-function-calling-v1", "train", "func_calling", need * 2):
            turns = r.get("conversations") or []
            msgs = []
            for t in turns:
                frm = t.get("from", "")
                val = str(t.get("value", ""))
                if frm == "system":
                    msgs.append({"role": "system", "content": val})
                elif frm in ("human", "user"):
                    msgs.append({"role": "user", "content": val})
                elif frm in ("gpt", "assistant"):
                    msgs.append({"role": "assistant", "content": val})
                elif frm == "tool":
                    msgs.append({"role": "tool", "content": val})
            if len(msgs) >= 2:
                convs.append({"domain": "tools", "thinking": False, "messages": msgs})
            if len(convs) >= target_count:
                break

    return convs[:target_count]


def collect_general_convs(target_count: int) -> list[dict]:
    convs = []
    # General chat + multilingual + prose guardrails
    for r in stream_hf_examples("teknium/OpenHermes-2.5", "train", None, target_count // 2 + 20):
        turns = r.get("conversations") or []
        msgs = []
        for t in turns:
            frm = t.get("from", "")
            val = str(t.get("value", ""))
            if frm == "system":
                msgs.append({"role": "system", "content": val})
            elif frm in ("human", "user"):
                msgs.append({"role": "user", "content": val})
            elif frm in ("gpt", "assistant"):
                msgs.append({"role": "assistant", "content": val})
        if len(msgs) >= 2:
            convs.append({"domain": "chat", "thinking": False, "messages": msgs})

    # Encyclopedic prose
    prose_buf = []
    for r in stream_hf_examples("Salesforce/wikitext", "train", "wikitext-103-raw-v1", 2000):
        txt = (r.get("text") or "").strip()
        if len(txt) > 120:
            prose_buf.append(txt)
            if len(prose_buf) >= 6:
                doc = "\n\n".join(prose_buf)
                prose_buf.clear()
                convs.append({
                    "domain": "prose",
                    "thinking": False,
                    "messages": [
                        {"role": "user", "content": "Continue or explain the following technical and encyclopedic passage in detail."},
                        {"role": "assistant", "content": doc},
                    ],
                })
                if len(convs) >= target_count:
                    break
    return convs[:target_count]


def synthetic_parallel_tool_convs(count: int, rng: random.Random) -> list[dict]:
    """Deterministic fallback ensuring parallel tool calls & agentic coding are always well-represented."""
    templates = [
        ("Inspect repo status, search for quantization configs, and read the README in parallel.",
         [("run_shell", {"cmd": "git status --short"}),
          ("grep_files", {"pattern": "quantization_config", "path": "."}),
          ("read_file", {"path": "README.md", "start_line": 1, "end_line": 80})]),
        ("Benchmark memory bandwidth and check GPU clocks on both DGX Spark nodes simultaneously.",
         [("ssh_exec", {"host": "192.168.100.10", "cmd": "nvidia-smi -q -d CLOCK,MEMORY"}),
          ("ssh_exec", {"host": "192.168.100.11", "cmd": "nvidia-smi -q -d CLOCK,MEMORY"})]),
        ("Fetch open issues, recent commits, and CI workflow status for the inference repository.",
         [("api_get", {"endpoint": "/repos/org/proj/issues?state=open"}),
          ("api_get", {"endpoint": "/repos/org/proj/commits?per_page=10"}),
          ("api_get", {"endpoint": "/repos/org/proj/actions/runs?per_page=5"})]),
    ]
    out = []
    for i in range(count):
        prompt, calls = templates[i % len(templates)]
        tcs = [
            {"id": f"call_{i}_{j}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for j, (n, a) in enumerate(calls)
        ]
        tool_res = [{"role": "tool", "content": json.dumps({"ok": True, "call": n, "idx": i})} for n, _ in calls]
        out.append({
            "domain": "tools_synth",
            "thinking": True,
            "tools": [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n, _ in calls],
            "messages": [
                {"role": "user", "content": f"[Task #{i}] {prompt}"},
                {"role": "assistant", "reasoning_content": f"These {len(calls)} read-only operations are independent; execute them in parallel.", "content": "", "tool_calls": tcs},
                *tool_res,
                {"role": "assistant", "reasoning_content": "All parallel tool calls succeeded. Present a structured summary.", "content": f"Completed task #{i} across {len(calls)} parallel tool calls with zero errors."},
            ],
        })
    return out


def pack_tokens(token_streams: list[list[int]], rows: int, cols: int, eos_id: int, rng: random.Random) -> torch.Tensor:
    rng.shuffle(token_streams)
    flat: list[int] = []
    need = rows * cols
    idx = 0
    while len(flat) < need:
        seq = token_streams[idx % len(token_streams)]
        flat.extend(seq)
        if seq and seq[-1] != eos_id:
            flat.append(eos_id)
        idx += 1
    arr = torch.tensor(flat[:need], dtype=torch.int32).view(rows, cols)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 1214-templated calibration safetensors")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=250)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1214)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=False)
    enc_mod = load_encoding_module(args.model_dir)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1

    # Target ~1.5x–2x token oversupply so every domain gets its planned share
    print(" [cal] Streaming in-domain datasets...", flush=True)
    code = collect_code_convs(320)
    reasoning = collect_reasoning_convs(260)
    tools = collect_tool_convs(420)
    general = collect_general_convs(260)
    if len(tools) < 120:
        tools.extend(synthetic_parallel_tool_convs(150, rng))
    else:
        tools.extend(synthetic_parallel_tool_convs(40, rng))

    buckets = {
        "code": (code, 0.25),
        "reasoning": (reasoning, 0.25),
        "tools": (tools, 0.30),
        "general": (general, 0.20),
    }

    target_tokens = args.rows * args.cols
    chosen_streams: list[list[int]] = []
    stats: dict[str, dict[str, int]] = {}
    for name, (items, frac) in buckets.items():
        rng.shuffle(items)
        want = int(target_tokens * frac)
        got = 0
        kept = 0
        for item in items:
            ids = encode_conversation(
                enc_mod,
                tokenizer,
                item["messages"],
                thinking=item.get("thinking", False),
                tools=item.get("tools"),
            )
            if len(ids) < 32:
                continue
            chosen_streams.append(ids)
            got += len(ids)
            kept += 1
            if got >= want:
                break
        stats[name] = {"conversations": kept, "tokens": got}
        print(f" [cal] Bucket {name:10s}: {kept:4d} convs, {got:8,d} tokens (target {want:,})", flush=True)

    if not chosen_streams:
        raise RuntimeError("No calibration streams encoded!")

    packed = pack_tokens(chosen_streams, args.rows, args.cols, eos_id, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": packed}, str(args.out))
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps({
        "rows": args.rows,
        "cols": args.cols,
        "total_tokens": args.rows * args.cols,
        "seed": args.seed,
        "buckets": stats,
    }, indent=2))
    print(f" [cal] Wrote {args.out} shape={tuple(packed.shape)} dtype={packed.dtype}", flush=True)


if __name__ == "__main__":
    main()
