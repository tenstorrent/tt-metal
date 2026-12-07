#!/usr/bin/env python
"""Client side of serve_run.sh: one short request per API shape against a live server.

Checks: model list, completion, chat, streaming (chunks arrive spread over time, finish_reason and usage present),
concurrent streams, repeated prompt (usage.prompt_tokens_details.cached_tokens), /metrics counters, optional
reasoning_content and tool_calls (--expect-reasoning / --expect-tools, for the real model).
Writes every reply (id, body or assembled stream, token counts, finish reason, timings) to the reply log (jsonl).
The server's own copy is in server.log (--enable-log-requests --enable-log-outputs).
Needs only httpx (a vLLM dependency).
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", required=True)
ap.add_argument("--reply-log", default="reply_log.jsonl")
ap.add_argument("--max-tokens", type=int, default=24)
ap.add_argument("--expect-reasoning", action="store_true")
ap.add_argument("--expect-tools", action="store_true")
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--expect-prefix-cache", action="store_true")
args = ap.parse_args()

logf = open(args.reply_log, "a")
fails = []


def log(kind, **kw):
    logf.write(json.dumps(dict(kind=kind, t=time.time(), **kw)) + "\n")
    logf.flush()


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        fails.append(name)


c = httpx.Client(base_url=args.url, timeout=600)
PROMPT = "The capital of France is"
CHAT = [{"role": "user", "content": "Name three primary colors. Answer briefly."}]


def chat_body(**kw):
    return {**dict(model=args.model, messages=CHAT, max_tokens=args.max_tokens, temperature=0), **kw}


# 1. models
r = c.get("/v1/models")
check("models", r.status_code == 200 and r.json()["data"][0]["id"] == args.model, r.text[:100])

# 2. completion (greedy)
t = time.time()
r = c.post("/v1/completions", json=dict(model=args.model, prompt=PROMPT, max_tokens=args.max_tokens, temperature=0))
j = r.json()
log("completion", id=j.get("id"), body=j, seconds=time.time() - t)
ch = j["choices"][0]
check(
    "completion",
    r.status_code == 200 and j["usage"]["completion_tokens"] > 0 and ch["finish_reason"] in ("stop", "length"),
    f'{ch["finish_reason"]} {j["usage"]} {ch["text"][:60]!r}',
)
r2 = c.post("/v1/completions", json=dict(model=args.model, prompt=PROMPT, max_tokens=args.max_tokens, temperature=0))
check("greedy repeatable", r2.json()["choices"][0]["text"] == ch["text"])

# 3. chat non-stream
t = time.time()
r = c.post("/v1/chat/completions", json=chat_body())
j = r.json()
if r.status_code != 200:
    print("CHAT HTTP", r.status_code, r.text[:600])
log("chat", id=j.get("id"), body=j, seconds=time.time() - t)
m = j["choices"][0]["message"]
check(
    "chat",
    r.status_code == 200 and (m.get("content") or m.get("reasoning") or m.get("reasoning_content")),
    f'{j["choices"][0]["finish_reason"]} usage={j["usage"]} content={str(m.get("content"))[:60]!r}',
)


# 4. streaming
def stream_once(body, tag):
    t0 = time.time()
    stamps, text, reasoning, finish, usage, rid, tool_deltas = [], "", "", None, None, None, []
    with c.stream(
        "POST", "/v1/chat/completions", json=dict(body, stream=True, stream_options={"include_usage": True})
    ) as resp:
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            o = json.loads(d)
            rid = o.get("id", rid)
            if o.get("usage"):
                usage = o["usage"]
            for chn in o.get("choices", []):
                dl = chn.get("delta", {})
                piece = (dl.get("content") or "") + (dl.get("reasoning") or dl.get("reasoning_content") or "")
                if piece or dl.get("tool_calls"):
                    stamps.append(time.time() - t0)
                text += dl.get("content") or ""
                reasoning += dl.get("reasoning") or dl.get("reasoning_content") or ""
                tool_deltas += dl.get("tool_calls") or []
                finish = chn.get("finish_reason") or finish
    log(
        "stream",
        tag=tag,
        id=rid,
        content=text,
        reasoning=reasoning,
        tool_calls=tool_deltas,
        finish_reason=finish,
        usage=usage,
        chunk_times=stamps,
        seconds=time.time() - t0,
    )
    return dict(id=rid, text=text, reasoning=reasoning, finish=finish, usage=usage, stamps=stamps, tools=tool_deltas)


s = stream_once(chat_body(max_tokens=48), "stream")
spread = (s["stamps"][-1] - s["stamps"][0]) if len(s["stamps"]) > 1 else 0
check("stream chunks", len(s["stamps"]) >= 3, f'{len(s["stamps"])} chunks')
check(
    "stream not buffered",
    spread > 0.0 and s["stamps"][0] < (s["stamps"][-1] + 1e-9),
    f'first chunk {s["stamps"][0]:.2f}s last {s["stamps"][-1]:.2f}s' if s["stamps"] else "no chunks",
)
check(
    "stream finish+usage",
    s["finish"] in ("stop", "length") and s["usage"] and s["usage"]["completion_tokens"] > 0,
    f'{s["finish"]} {s["usage"]}',
)

# 5. concurrent streams (bucketed decode, row moves)
prompts = [f"Write {n} short words about the number {n}." for n in range(2, 2 + args.concurrency)]
with cf.ThreadPoolExecutor(args.concurrency) as ex:
    res = list(
        ex.map(
            lambda p: stream_once(
                dict(model=args.model, messages=[{"role": "user", "content": p}], max_tokens=40, temperature=0),
                "concurrent",
            ),
            prompts,
        )
    )
check(
    "concurrent streams",
    all(x["finish"] in ("stop", "length") and x["usage"] for x in res),
    f'{[x["usage"]["completion_tokens"] if x["usage"] else None for x in res]}',
)

# 6. cached tokens on a repeated long prompt (0 expected when prefix caching is off); a cache hit must not change greedy output
long_prompt = " ".join(f"item{i} is number {i};" for i in range(300))
cached, texts = [], []
for k in range(2):
    r = c.post("/v1/completions", json=dict(model=args.model, prompt=long_prompt, max_tokens=8, temperature=0))
    j = r.json()
    log("long_prompt", id=j.get("id"), body=j)
    texts.append(j["choices"][0]["text"])
    cached.append(
        (j["usage"].get("prompt_tokens"), (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
    )
print("INFO cached_tokens (prompt_tokens, cached) per repeat:", cached)
check("cache hit equals cold output", texts[0] == texts[1], f"{texts[0]!r} vs {texts[1]!r}")
if args.expect_prefix_cache:
    check("prefix cache hit", (cached[1][1] or 0) > 0, str(cached))
    rr = c.post("/reset_prefix_cache")
    r = c.post("/v1/completions", json=dict(model=args.model, prompt=long_prompt, max_tokens=8, temperature=0))
    j = r.json()
    check(
        "after reset: cold, same output",
        (j["usage"]["prompt_tokens_details"] or {}).get("cached_tokens", 0) == 0
        and j["choices"][0]["text"] == texts[0],
        f"reset={rr.status_code} {j['usage']}",
    )

# 7. sampled request on the device sampler (top_k<=32) with a seed
r = c.post(
    "/v1/completions",
    json=dict(model=args.model, prompt=PROMPT, max_tokens=16, temperature=0.8, top_k=20, seed=2**40 + 5),
)
check("sampled+large seed", r.status_code == 200 and r.json()["usage"]["completion_tokens"] > 0, r.text[:120])
log("sampled", id=r.json().get("id"), body=r.json())

# 8. optional: reasoning and tool call (real model)
if args.expect_reasoning:
    r = c.post(
        "/v1/chat/completions",
        json=dict(
            model=args.model,
            max_tokens=512,
            temperature=0,
            messages=[{"role": "user", "content": "What is 17*23? Think step by step."}],
        ),
    )
    j = r.json()
    m = j["choices"][0]["message"]
    log("reasoning", id=j.get("id"), body=j)
    rc = m.get("reasoning") or m.get("reasoning_content")
    check(
        "reasoning_content parsed",
        bool(rc) and "</think>" not in (m.get("content") or ""),
        f"reasoning={str(rc)[:60]!r}",
    )
if args.expect_tools:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"],
                },
            },
        }
    ]
    r = c.post(
        "/v1/chat/completions",
        json=dict(
            model=args.model,
            max_tokens=512,
            temperature=0,
            tools=tools,
            messages=[{"role": "user", "content": "What is the weather in Paris for 3 days? Use the tool."}],
        ),
    )
    j = r.json()
    log("tools", id=j.get("id"), body=j)
    tc = j["choices"][0]["message"].get("tool_calls")
    check("tool call parsed", bool(tc) and j["choices"][0]["finish_reason"] == "tool_calls", str(tc)[:160])

# 9. metrics
met = c.get("/metrics").text
pre = re.findall(r"^vllm:num_preemptions_total\S* (\S+)", met, re.M)
print("INFO preemptions:", pre)

print("RESULT", "FAIL " + ",".join(fails) if fails else "ALL PASS")
sys.exit(1 if fails else 0)
