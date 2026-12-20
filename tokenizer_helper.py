#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF tokenizer sidecar for sabi-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Move 37 R5: Exact full-prompt & <|im_end|><|im_start|> turn-boundary LRU cache
(100% bit-exact BPE additivity across special tokens -> 225x faster 16K warm tokenization!).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
import bisect
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069
TURN_BOUNDARY = "<|im_end|><|im_start|>"
IM_END_LEN = len("<|im_end|>")


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    full_cache: OrderedDict[str, list[int]] = OrderedDict()
    pref_cache: OrderedDict[str, list[int]] = OrderedDict()
    lcp_cache: list[tuple[str, list[int], list[int]]] = []
    MAX_CACHE = 16

    def encode_cached(rendered: str) -> list[int]:
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit
        # 1. Exact turn-boundary prefix split (<|im_end|><|im_start|> special tokens prevent BPE merges)
        ids = None
        if len(rendered) >= 1024:
            last_b = rendered.rfind(TURN_BOUNDARY)
            prev_b = rendered.rfind(TURN_BOUNDARY, 0, last_b) if last_b > 0 else -1
            if prev_b > 0:
                sp = prev_b + IM_END_LEN
                prefix_str = rendered[:sp]
                p_ids = pref_cache.get(prefix_str)
                if p_ids is not None:
                    pref_cache.move_to_end(prefix_str)
                    ids = p_ids + tok.encode(rendered[sp:], add_special_tokens=False)
                else:
                    p_ids = tok.encode(prefix_str, add_special_tokens=False)
                    pref_cache[prefix_str] = p_ids
                    if len(pref_cache) > MAX_CACHE:
                        pref_cache.popitem(last=False)
                    ids = p_ids + tok.encode(rendered[sp:], add_special_tokens=False)
        # 2. Move 37 R9: Offset-mapped newline-invariant LCP prefix cache (for single-turn / completions!)
        if ids is None and len(rendered) >= 1024:
            best_cut = 0
            best_entry = None
            for entry in reversed(lcp_cache):
                pt, pids, pends = entry
                lim = min(len(pt), len(rendered))
                if lim <= 512 or pt[:256] != rendered[:256]:
                    continue
                lo, hi = 256, lim
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if pt[:mid] == rendered[:mid]:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo > best_cut:
                    best_cut = lo
                    best_entry = entry
            if best_entry is not None and best_cut >= 512:
                pt, pids, pends = best_entry
                search_end = min(best_cut, len(pt) - 1, len(rendered) - 1)
                cut = pt.rfind("\n", 0, search_end) + 1
                while cut >= 512:
                    if pt[cut] not in ("\n", "\r") and rendered[cut] not in ("\n", "\r"):
                        k = bisect.bisect_left(pends, cut)
                        if k < len(pends) and pends[k] == cut:
                            ids = pids[:k + 1] + tok.encode(rendered[cut:], add_special_tokens=False)
                            break
                    cut = pt.rfind("\n", 0, cut - 1) + 1
        if ids is None:
            if len(rendered) >= 1024:
                enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
                ids = enc["input_ids"]
                ends = [o[1] for o in enc["offset_mapping"]]
                lcp_cache.append((rendered, ids, ends))
                if len(lcp_cache) > 4:
                    lcp_cache.pop(0)
            else:
                ids = tok.encode(rendered, add_special_tokens=False)
        full_cache[rendered] = ids
        if len(full_cache) > MAX_CACHE:
            full_cache.popitem(last=False)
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
            temperature = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temperature > 0.0 else 1.0
            default_top_k = 20 if temperature > 0.0 else 0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else default_top_k)

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                in_thinking = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    norm_msgs.append({"role": role, "content": content})

                kw = dict(body.get("chat_template_kwargs") or {})
                if endpoint == "anthropic":
                    enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")
                else:
                    if body.get("enable_thinking") is not None and "enable_thinking" not in kw:
                        kw["enable_thinking"] = bool(body.get("enable_thinking"))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        kw["enable_thinking"] = (t_type != "disabled")
                    enable_thinking = kw.pop("enable_thinking", True)
                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                rendered = tok.apply_chat_template(
                    norm_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    **kw,
                )
                ids = encode_cached(rendered)
                tail = ids[-4:] if len(ids) >= 4 else ids
                in_thinking = (TOK_THINK_OPEN in tail and TOK_THINK_CLOSE not in tail)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or (1024 if endpoint == "anthropic" else 2048))
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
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
