#!/usr/bin/env python3
"""Full Live HTTP Qualification Gate for sabi-noema-metal (port 8110)."""
import asyncio
import json
import os
import re
import socket
import statistics
import subprocess
import time
from pathlib import Path

import httpx

PORT = os.environ.get("SABI_PORT") or os.environ.get("PORT") or "8110"
BASE = os.environ.get("SABI_URL") or f"http://127.0.0.1:{PORT}"

PROMPTS = [
    ("code_fib", "Write a concise Python function using fast doubling to compute the nth Fibonacci number, with type hints and edge-case handling."),
    ("math_dp", "Solve a 0/1 knapsack problem with 4 items (weights 2,3,4,5 and values 3,4,5,6) and capacity 8 using dynamic programming. Show the DP table and optimal value."),
    ("prose_sys", "Explain how modern operating systems implement virtual memory, page tables, TLBs, and copy-on-write in 3 clear paragraphs."),
    ("logic_grid", "Three people (Alice, Bob, Carol) live in red, blue, and green houses and own a cat, dog, and fish. Alice does not live in the red house. The dog owner lives in the blue house. Bob owns the fish. Carol lives in the green house. Who lives in which house and owns which pet?"),
    ("json_api", "Generate a valid OpenAPI 3.0.3 JSON specification snippet for an Orders API with POST /orders accepting customer_id, items (sku, qty, price), and currency."),
    ("sql_opt", "Given a 500M-row PostgreSQL table events(id, user_id, event_type, created_at, payload), explain how to optimize SELECT * FROM events WHERE user_id = $1 AND created_at >= $2 ORDER BY created_at DESC LIMIT 50."),
]

def get_swap_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val

def get_server_rss_gib() -> float:
    try:
        pid = int(Path(f"logs/server-{PORT}.pid").read_text().strip())
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / (1024.0 * 1024.0)
    except Exception:
        return 0.0

async def stream_chat(client: httpx.AsyncClient, messages, max_tokens=256, temperature=0.0,
                      enable_thinking=False, seed=42):
    body = {
        "model": "sabi-noema-1.5",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature > 0:
        body["top_p"] = 0.95
        body["top_k"] = 20
    t0 = time.perf_counter()
    ttft = None
    content_parts, reason_parts = [], []
    usage = {}
    async with client.stream("POST", f"{BASE}/v1/chat/completions", json=body, timeout=300.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = ((obj.get("choices") or [{}])[0].get("delta")) or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if (rc or ct) and ttft is None:
                ttft = time.perf_counter() - t0
            if rc:
                reason_parts.append(rc)
            if ct:
                content_parts.append(ct)
    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    ctoks = usage.get("completion_tokens", 0)
    ptoks = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_s = max(wall - ttft, 1e-6)
    dec_tps = max(ctoks - 1, 0) / dec_s if ctoks > 1 else ctoks / wall
    e2e_tps = ctoks / wall if wall > 0 else 0.0
    return {
        "ttft_s": ttft, "wall_s": wall, "dec_toks_s": dec_tps, "e2e_toks_s": e2e_tps,
        "prompt_tokens": ptoks, "cached_tokens": cached, "completion_tokens": ctoks,
        "text": "".join(content_parts), "reasoning": "".join(reason_parts),
    }

def build_needle_messages(target_chars: int, depth_frac: float, code: str, question: str):
    filler = (
        "Telemetry archive entry: distributed storage nodes verified checksum parity across replication shards, "
        "maintaining nominal NVMe temperature, stable ring quorum, and zero packet retransmission anomalies.\n"
    )
    needle = f"CRITICAL ARCHIVE RECORD: The unique authorization code for Sector 9 is {code}. Remember {code} verbatim.\n"
    n_lines = max(10, target_chars // len(filler))
    ins = int(n_lines * depth_frac)
    doc = "".join([filler] * ins + [needle] + [filler] * (n_lines - ins))
    return [
        {"role": "system", "content": doc},
        {"role": "user", "content": question},
    ]

async def run_qual():
    swap_before = get_swap_mb()
    subprocess.run(["./start.sh", "stop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    t_start = time.perf_counter()
    subprocess.run(["./start.sh", "start"], check=True)
    cold_start_s = time.perf_counter() - t_start
    rss_start = get_server_rss_gib()
    print(f"[1/8] Cold start.sh: {cold_start_s:.2f}s | RSS={rss_start:.2f} GiB | swap={swap_before:.1f} MB", flush=True)

    async with httpx.AsyncClient() as client:
        h = (await client.get(f"{BASE}/health", timeout=10.0)).json()
        m = (await client.get(f"{BASE}/v1/models", timeout=10.0)).json()
        print(f"      /health={h.get('status')} | /v1/models={[x['id'] for x in m.get('data', [])]}", flush=True)

        # Warmup
        await stream_chat(client, [{"role": "user", "content": "Say ok."}], max_tokens=8, temperature=0.0)

        print("[2/8] c1 T=0.0 (6 prompts, 256 tok)...", flush=True)
        c1_t0 = {}
        for name, prompt in PROMPTS:
            r = await stream_chat(client, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0, enable_thinking=False)
            c1_t0[name] = r
            print(f"      {name:10s}: dec={r['dec_toks_s']:6.2f} tok/s  e2e={r['e2e_toks_s']:6.2f}  ttft={r['ttft_s']*1e3:6.1f}ms  toks={r['completion_tokens']}", flush=True)
        c1_t0_med = statistics.median([r["dec_toks_s"] for r in c1_t0.values()])
        c1_t0_max = max(r["dec_toks_s"] for r in c1_t0.values())
        print(f"      => MEDIAN c1 T=0.0: {c1_t0_med:.2f} tok/s (max {c1_t0_max:.2f})", flush=True)

        print("[3/8] c1 T=0.6 (6 prompts, 256 tok)...", flush=True)
        c1_t06 = {}
        for i, (name, prompt) in enumerate(PROMPTS):
            r = await stream_chat(client, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.6, enable_thinking=False, seed=100 + i)
            c1_t06[name] = r
            print(f"      {name:10s}: dec={r['dec_toks_s']:6.2f} tok/s  toks={r['completion_tokens']}", flush=True)
        c1_t06_med = statistics.median([r["dec_toks_s"] for r in c1_t06.values()])
        print(f"      => MEDIAN c1 T=0.6: {c1_t06_med:.2f} tok/s", flush=True)

        print("[4/8] c4 Concurrent T=0.0 & T=0.6 (4 x 256 tok)...", flush=True)
        c4_prompts = [PROMPTS[0], PROMPTS[1], PROMPTS[2], PROMPTS[4]]
        t0 = time.perf_counter()
        c4_t0_res = await asyncio.gather(*[
            stream_chat(client, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0, enable_thinking=False)
            for _, p in c4_prompts
        ])
        c4_t0_wall = time.perf_counter() - t0
        c4_t0_toks = sum(r["completion_tokens"] for r in c4_t0_res)
        c4_t0_agg = c4_t0_toks / c4_t0_wall
        c4_t0_sum = sum(r["dec_toks_s"] for r in c4_t0_res)
        c4_exact = sum(1 for (k, _), r in zip(c4_prompts, c4_t0_res) if r["text"] == c1_t0[k]["text"])
        c4_p120 = sum(1 for (k, _), r in zip(c4_prompts, c4_t0_res) if r["text"][:120] == c1_t0[k]["text"][:120])
        print(f"      => c4 T=0.0: agg={c4_t0_agg:.2f} sum_dec={c4_t0_sum:.2f} toks={c4_t0_toks} wall={c4_t0_wall:.2f}s | c1==c4 exact={c4_exact}/4 p120={c4_p120}/4", flush=True)

        t0 = time.perf_counter()
        c4_t06_res = await asyncio.gather(*[
            stream_chat(client, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6, enable_thinking=False, seed=200 + i)
            for i, (_, p) in enumerate(c4_prompts)
        ])
        c4_t06_wall = time.perf_counter() - t0
        c4_t06_toks = sum(r["completion_tokens"] for r in c4_t06_res)
        c4_t06_agg = c4_t06_toks / c4_t06_wall
        c4_t06_sum = sum(r["dec_toks_s"] for r in c4_t06_res)
        print(f"      => c4 T=0.6: agg={c4_t06_agg:.2f} sum_dec={c4_t06_sum:.2f} toks={c4_t06_toks} wall={c4_t06_wall:.2f}s", flush=True)

        print("[5/8] 4K Cold Prefill + Needle + 4K Warm (sys+newQ & exact repeat)...", flush=True)
        m4k_cold = build_needle_messages(24000, 0.5, "ZIRCON-8842-NOVA", "What is the exact authorization code for Sector 9? Reply with the code only.")
        r4_cold = await stream_chat(client, m4k_cold, max_tokens=32, temperature=0.0)
        pf_4k_tps = r4_cold["prompt_tokens"] / r4_cold["ttft_s"]
        n4_ok = "ZIRCON-8842-NOVA" in r4_cold["text"]
        print(f"      4K Cold : {pf_4k_tps:.1f} tok/s (ttft={r4_cold['ttft_s']:.3f}s, ptoks={r4_cold['prompt_tokens']}) needle={n4_ok} got={r4_cold['text'].strip()[:40]!r}", flush=True)

        r4_exact = await stream_chat(client, m4k_cold, max_tokens=32, temperature=0.0)
        w4_ex_ok = ("ZIRCON-8842-NOVA" in r4_exact["text"] and r4_exact["cached_tokens"] == r4_exact["prompt_tokens"])
        print(f"      4K Warm (exact): ttft={r4_exact['ttft_s']*1e3:.1f}ms cached={r4_exact['cached_tokens']}/{r4_exact['prompt_tokens']} pass={w4_ex_ok}", flush=True)

        m4k_warm_q = [m4k_cold[0], {"role": "user", "content": "Repeat the Sector 9 code verbatim from the archive record."}]
        r4_warm = await stream_chat(client, m4k_warm_q, max_tokens=32, temperature=0.0)
        w4_ok = ("ZIRCON-8842-NOVA" in r4_warm["text"] and r4_warm["cached_tokens"] > 3500)
        print(f"      4K Warm (new Q): ttft={r4_warm['ttft_s']*1e3:.1f}ms cached={r4_warm['cached_tokens']}/{r4_warm['prompt_tokens']} pass={w4_ok}", flush=True)

        print("[6/8] 16K Cold Prefill + 3/3 16K Needle (10%, 50%, 90%) + 16K Warm...", flush=True)
        n16_cases = []
        last_m16 = None
        for depth, code in [(0.10, "COBALT-4193-APEX"), (0.50, "QUARTZ-7721-LYRA"), (0.90, "AMBER-5508-ORION")]:
            m16 = build_needle_messages(93000, depth, code, "What is the exact authorization code for Sector 9? Reply with the code only.")
            last_m16 = m16
            r16 = await stream_chat(client, m16, max_tokens=32, temperature=0.0)
            tps = r16["prompt_tokens"] / r16["ttft_s"]
            ok = code in r16["text"]
            n16_cases.append({"depth": int(depth*100), "code": code, "pass": ok, "ptoks": r16["prompt_tokens"], "ttft_s": round(r16["ttft_s"], 3), "toks_s": round(tps, 1), "got": r16["text"].strip()[:40]})
            print(f"      16K Needle @{int(depth*100)}%: {tps:.1f} tok/s (ttft={r16['ttft_s']:.3f}s, ptoks={r16['prompt_tokens']}) pass={ok} got={r16['text'].strip()[:40]!r}", flush=True)

        m16_warm = [last_m16[0], {"role": "user", "content": "State only the Sector 9 authorization code from the archive."}]
        r16_warm = await stream_chat(client, m16_warm, max_tokens=32, temperature=0.0)
        w16_ok = ("AMBER-5508-ORION" in r16_warm["text"] and r16_warm["cached_tokens"] > 15000)
        print(f"      16K Warm (new Q): ttft={r16_warm['ttft_s']*1e3:.1f}ms cached={r16_warm['cached_tokens']}/{r16_warm['prompt_tokens']} pass={w16_ok}", flush=True)

        print("[7/8] Thinking Mode (enable_thinking=True)...", flush=True)
        r_think = await stream_chat(client, [{"role": "user", "content": "Compute 17 * 23 + 9. Show brief steps and give the final answer."}], max_tokens=256, temperature=0.0, enable_thinking=True)
        think_ok = (len(r_think["reasoning"]) > 10 and "400" in r_think["text"])
        print(f"      Thinking: dec={r_think['dec_toks_s']:.2f} tok/s | toks={r_think['completion_tokens']} think_chars={len(r_think['reasoning'])} content_chars={len(r_think['text'])} pass={think_ok}", flush=True)

        print("[8/8] Anthropic /v1/messages (NS + SSE) & /v1/completions...", flush=True)
        ar = await client.post(f"{BASE}/v1/messages", json={
            "model": "sabi-noema-1.5",
            "messages": [{"role": "user", "content": "Compute 29 * 31. Give just the answer."}],
            "max_tokens": 128, "temperature": 0.0, "thinking": {"type": "enabled"},
        }, timeout=120.0)
        ar.raise_for_status()
        aj = ar.json()
        atypes = [b.get("type") for b in aj.get("content", [])]
        atext = "".join(b.get("text", "") for b in aj.get("content", []) if b.get("type") == "text")
        anth_ns_ok = (aj.get("type") == "message" and "thinking" in atypes and "text" in atypes and "899" in atext)
        print(f"      Anthropic NS : types={atypes} pass={anth_ns_ok} text={atext.strip()[:60]!r}", flush=True)

        aevs, atxt = [], []
        async with client.stream("POST", f"{BASE}/v1/messages", json={
            "model": "sabi-noema-1.5",
            "messages": [{"role": "user", "content": "Say hello in 3 words."}],
            "max_tokens": 32, "temperature": 0.0, "stream": True,
        }, timeout=120.0) as sr:
            sr.raise_for_status()
            async for line in sr.aiter_lines():
                if line.startswith("event: "):
                    aevs.append(line[7:].strip())
                elif line.startswith("data: "):
                    d = json.loads(line[6:])
                    if d.get("type") == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta":
                        atxt.append(d["delta"]["text"])
        anth_sse_ok = ("message_start" in aevs and "message_stop" in aevs and len("".join(atxt).strip()) > 0)
        print(f"      Anthropic SSE: events={len(aevs)} pass={anth_sse_ok} text={''.join(atxt).strip()!r}", flush=True)

        cr = await client.post(f"{BASE}/v1/completions", json={
            "model": "sabi-noema-1.5", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0,
        }, timeout=60.0)
        cr.raise_for_status()
        ct = (cr.json().get("choices") or [{}])[0].get("text", "")
        comp_ok = ("Paris" in ct)
        print(f"      /v1/completions: pass={comp_ok} text={ct.strip()[:50]!r}", flush=True)

        stats_final = (await client.get(f"{BASE}/stats", timeout=10.0)).json()

    rss_end = get_server_rss_gib()
    swap_delta = max(0.0, get_swap_mb() - swap_before)
    n16_pass = sum(1 for x in n16_cases if x["pass"])
    all_pass = bool(n4_ok and w4_ok and w4_ex_ok and n16_pass == 3 and w16_ok and think_ok and anth_ns_ok and anth_sse_ok and comp_ok and swap_delta < 5.0)
    print(f"=== FINAL: RSS={rss_end:.2f} GiB | swap_delta={swap_delta:.1f} MB | dflash2={stats_final.get('dflash2')} ===", flush=True)

    out = {
        "host": socket.gethostname(),
        "engine": "sabi-noema-metal",
        "model": "sabi-noema-1.5",
        "port": int(PORT),
        "all_pass": all_pass,
        "cold_start_s": round(cold_start_s, 2),
        "rss_start_gib": round(rss_start, 2),
        "rss_end_gib": round(rss_end, 2),
        "swap_delta_mb": round(swap_delta, 1),
        "c1_t0_med": round(c1_t0_med, 2),
        "c1_t0_max": round(c1_t0_max, 2),
        "c1_t0": {k: {"dec": round(v["dec_toks_s"], 2), "e2e": round(v["e2e_toks_s"], 2), "ttft_ms": round(v["ttft_s"]*1e3, 1), "toks": v["completion_tokens"]} for k, v in c1_t0.items()},
        "c1_t06_med": round(c1_t06_med, 2),
        "c1_t06": {k: {"dec": round(v["dec_toks_s"], 2), "toks": v["completion_tokens"]} for k, v in c1_t06.items()},
        "c4_t0": {"agg_e2e": round(c4_t0_agg, 2), "sum_dec": round(c4_t0_sum, 2), "toks": c4_t0_toks, "wall_s": round(c4_t0_wall, 2), "exact_c1_parity": f"{c4_exact}/4", "p120_parity": f"{c4_p120}/4"},
        "c4_t06": {"agg_e2e": round(c4_t06_agg, 2), "sum_dec": round(c4_t06_sum, 2), "toks": c4_t06_toks, "wall_s": round(c4_t06_wall, 2)},
        "pf_4k_cold": {"toks_s": round(pf_4k_tps, 1), "ttft_s": round(r4_cold["ttft_s"], 3), "ptoks": r4_cold["prompt_tokens"], "needle_pass": n4_ok},
        "pf_4k_warm": {"ttft_ms": round(r4_warm["ttft_s"]*1e3, 1), "cached": f"{r4_warm['cached_tokens']}/{r4_warm['prompt_tokens']}", "pass": w4_ok},
        "pf_4k_warm_exact": {"ttft_ms": round(r4_exact["ttft_s"]*1e3, 1), "cached": f"{r4_exact['cached_tokens']}/{r4_exact['prompt_tokens']}", "pass": w4_ex_ok},
        "pf_16k_cold_med": round(statistics.median([x["toks_s"] for x in n16_cases]), 1),
        "pf_16k_needles": n16_cases,
        "needle_16k_pass": f"{n16_pass}/3",
        "pf_16k_warm": {"ttft_ms": round(r16_warm["ttft_s"]*1e3, 1), "cached": f"{r16_warm['cached_tokens']}/{r16_warm['prompt_tokens']}", "pass": w16_ok},
        "thinking": {"dec": round(r_think["dec_toks_s"], 2), "toks": r_think["completion_tokens"], "think_chars": len(r_think["reasoning"]), "content_chars": len(r_think["text"]), "pass": think_ok},
        "anthropic": {"non_stream_pass": anth_ns_ok, "stream_pass": anth_sse_ok},
        "completions_pass": comp_ok,
        "dflash2_stats": stats_final.get("dflash2"),
    }
    Path("qual_result.json").write_text(json.dumps(out, indent=2))
    print(f"QUAL GATE ALL_PASS={all_pass}", flush=True)
    if not all_pass:
        raise SystemExit(1)

if __name__ == "__main__":
    asyncio.run(run_qual())
