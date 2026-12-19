#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for mimo-flash-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
"""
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
                ids = tok.encode(str(prompt), add_special_tokens=False)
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
                ids = tok.encode(rendered, add_special_tokens=False)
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
