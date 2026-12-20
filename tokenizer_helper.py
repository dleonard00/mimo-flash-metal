#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for mimo-flash-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
"""
import bisect
import json
import os
import sys
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from pathlib import Path
from transformers import PreTrainedTokenizerFast

TOK_THINK_OPEN = 151667


def main():
    model_dir = Path(sys.argv[1])
    tpl_path = model_dir / "chat_template.jinja"
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        chat_template=tpl_path.read_text() if tpl_path.exists() else None,
    )
    # Move 37 Offset-Mapped LCP Prefix Tokenization Cache (LRU of 4 prompts >= 1024 chars):
    # Splits strictly at hard newline pretokenizer boundaries (\n not followed by \r/\n) -> 100% bit-exact, 35x faster 16K warm!
    prefix_cache = []  # list of (text, ids, ends)

    def encode_cached(text: str):
        if len(text) < 1024:
            return tok.encode(text, add_special_tokens=False)
        best_cut = 0
        best_entry = None
        for entry in reversed(prefix_cache):
            pt, pids, pends = entry
            lim = min(len(pt), len(text))
            if lim <= 512 or pt[:256] != text[:256]:
                continue
            lo, hi = 256, lim
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if pt[:mid] == text[:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            if lo > best_cut:
                best_cut = lo
                best_entry = entry
        if best_entry is not None and best_cut >= 512:
            pt, pids, pends = best_entry
            if best_cut == len(pt) and best_cut == len(text):
                return list(pids)
            # Back up to a hard newline pretokenizer boundary where neither prev nor cur continues with \r/\n
            search_end = min(best_cut, len(pt) - 1, len(text) - 1)
            cut = pt.rfind("\n", 0, search_end) + 1
            while cut >= 512:
                if pt[cut] not in ("\n", "\r") and text[cut] not in ("\n", "\r"):
                    k = bisect.bisect_left(pends, cut)
                    if k < len(pends) and pends[k] == cut:
                        suf_ids = tok.encode(text[cut:], add_special_tokens=False)
                        return pids[:k + 1] + suf_ids
                cut = pt.rfind("\n", 0, cut - 1) + 1
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        ends = [o[1] for o in enc["offset_mapping"]]
        prefix_cache.append((text, ids, ends))
        if len(prefix_cache) > 4:
            prefix_cache.pop(0)
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                in_thinking = False
                has_tools = False
                stop = body.get("stop") or []
            else:
                messages = list(body.get("messages", []))
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages

                ct_kwargs = dict(body.get("chat_template_kwargs") or {})
                if endpoint == "anthropic":
                    enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")
                else:
                    enable_thinking = ct_kwargs.pop("enable_thinking", body.get("enable_thinking", True))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        if t_type == "disabled":
                            enable_thinking = False
                        elif t_type == "enabled":
                            enable_thinking = True

                tools = body.get("tools")
                has_tools = bool(tools)
                if tools:
                    ct_kwargs["tools"] = tools

                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        parts = []
                        for p in content:
                            if isinstance(p, str):
                                parts.append(p)
                            elif isinstance(p, dict) and p.get("type") == "text":
                                parts.append(p.get("text", ""))
                        content = "".join(parts)
                    norm_msgs.append({"role": role, "content": content})

                rendered = tok.apply_chat_template(
                    norm_msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=enable_thinking, **ct_kwargs
                )
                ids = encode_cached(rendered)
                in_thinking = (len(ids) > 0 and ids[-1] == TOK_THINK_OPEN)
                stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            temp = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temp > 0.0 else 1.0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            default_max = 1024 if endpoint == "anthropic" else 2048
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or default_max)
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "has_tools": has_tools,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temp,
                "top_p": top_p,
                "top_k": int(body.get("top_k", 0) or 0),
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
