#!/usr/bin/env python3
"""Prefix caching + device grammar on the served path (both mistral parsers on): prefix_check.py's conversation
without logprobs (logprobs route a step to the host sampler), so every step is device-sampled under the grammar.
A second turn that extends the first hits the cache; the same turn with another cache_salt is a cold prefill; a
tool-call turn on the cached prefix too. Greedy texts (reasoning, content, tool calls) must match warm vs cold, and
the adapter's stats delta must show no host-sampled decode or prefill step and grammar-masked device steps.
python prefix_grammar_check.py PORT STATS.json [OUT.json]"""
import json
import sys
import time
import urllib.request
from pathlib import Path

PORT, STATS = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else None
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
facts = "\n".join(f"Fact {i}: the warehouse in district {i} stores {(i * 37) % 101} crates of item {chr(65 + i % 26)}."
                  for i in range(60))
sys1 = [{"role": "system", "content": "You answer questions about the inventory below, briefly.\n" + facts},
        {"role": "user", "content": "How many crates are stored in district 12?"}]
TOOLS = [{"type": "function", "function": {
    "name": "order_crates", "description": "Order more crates for a district",
    "parameters": {"type": "object", "properties": {"district": {"type": "integer"}, "count": {"type": "integer"}},
                   "required": ["district", "count"]}}}]


def stats():
    try:
        return json.loads(Path(STATS).read_text())
    except Exception:
        return {}


RUN = f"pg{int(time.time())}-"  # salts unique to this run (prefix_check.py on the same server uses a / b)


def chat(msgs, salt, n=40, tools=None):
    body = {"model": MODEL, "messages": msgs, "max_tokens": n, "temperature": 0, "reasoning_effort": "low",
            "cache_salt": RUN + salt}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=900))
    m = d["choices"][0]["message"]
    cached = (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    text = {"reasoning": m.get("reasoning") or m.get("reasoning_content"), "content": m.get("content"),
            "tool_calls": [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]}
    print(f"[prefix_grammar] salt={salt} prompt={d['usage']['prompt_tokens']} cached={cached} {time.time() - t:.1f}s "
          f"{json.dumps(text)[:300]}", flush=True)
    return m, text, cached or 0


before = stats()
m1, _, _ = chat(sys1, "a")
turn2 = sys1 + [{"role": "assistant", "content": m1.get("content") or ""},
                {"role": "user", "content": "And in district 13? Then list districts 14 to 16 the same way."}]
_, tw, cw = chat(turn2, "a", 64)
_, tc, cc = chat(turn2, "b", 64)
turn3 = sys1 + [{"role": "assistant", "content": m1.get("content") or ""},
                {"role": "user", "content": "Order 5 more crates for district 12 using the tool."}]
chat(turn3, "t", 64, TOOLS)  # seeds the cache for salt t (where the tools land in the prompt is the tokenizer's)
_, uw, uw_c = chat(turn3, "t", 64, TOOLS)
_, uc, uc_c = chat(turn3, "c", 64, TOOLS)
time.sleep(1.0)
after = stats()
delta = {k: after.get(k, 0) - before.get(k, 0) for k in ("decode_steps", "host_sampled", "device_sampled",
                                                         "device_grammar_steps", "prefill_host", "prefill_device",
                                                         "prefill_device_grammar")}
checks = {"warm turn hits the cache": cw > 0, "cold turn (other salt) does not": cc == 0,
          "warm == cold greedy text": tw == tc, "tool turn warm hits the cache": uw_c > 0,
          "tool turn cold does not": uc_c == 0, "tool turn warm == cold": uw == uc,
          "no host-sampled decode step": delta["decode_steps"] > 0 and delta["host_sampled"] == 0,
          "no host-sampled prefill step": delta["prefill_host"] == 0,
          "grammar-masked device steps": delta["device_grammar_steps"] > 0}
for k, v in checks.items():
    print(f"[prefix_grammar] {'ok  ' if v else 'FAIL'} {k}", flush=True)
ok = all(checks.values())
print(f"RES prefix_grammar stats delta {json.dumps(delta)}; host share "
      f"{delta['host_sampled'] / max(delta['decode_steps'], 1):.3f}", flush=True)
print("RES prefix_grammar check", "PASS" if ok else "FAIL", flush=True)
if OUT:
    Path(OUT).write_text(json.dumps({"checks": checks, "stats_delta": delta, "warm": tw, "cold": tc,
                                     "tool_warm": uw, "tool_cold": uc}, indent=1))
sys.exit(0 if ok else 1)
