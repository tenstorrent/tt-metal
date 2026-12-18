#!/usr/bin/env python3
"""Tiny OpenAI-compatible stub for dry-running the eval scripts (no model, no device).

  python stub_server.py --port 8099 [--gpqa-accuracy 0.7] [--swe-gold]

- GPQA prompts: replies with reasoning (reasoning_content + reasoning fields) and "Answer: X", picking the right
  letter with probability --gpqa-accuracy (it finds the gold option text in the dataset csv).
- Chat requests with tools (mini-SWE-agent): with --swe-gold, plays a scripted agent that applies the dataset's gold
  patch, writes patch.txt and submits it (so grading can be proven); otherwise submits an empty patch.
- Supports stream and non-stream, usage, finish_reason; --truncate-every N makes every Nth reply finish "length".
"""
import argparse, asyncio, base64, csv, json, random, re, sys, time, uuid
from pathlib import Path
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA

ROWS = list(csv.DictReader(open(DATA / "gpqa_diamond.csv", newline="", encoding="utf-8")))
SWE = {}
try:
    for l in open(DATA / "swebench_verified.jsonl"):
        d = json.loads(l); SWE[d["instance_id"]] = d
except FileNotFoundError:
    pass
COUNT = 0


def gpqa_answer(prompt, acc):
    m = re.search(r"\n\n(.*)\n\nA\) (.*)\nB\) (.*)\nC\) (.*)\nD\) (.*)$", prompt, re.S)
    q, opts = m.group(1).strip(), [m.group(i).strip() for i in range(2, 6)]
    gold = None
    for r in ROWS:
        if r["Question"].strip() == q:
            gold = opts.index(r["Correct Answer"].strip()); break
    if gold is None:
        gold = 0
    pick = gold if random.random() < acc else random.choice([i for i in range(4) if i != gold])
    return "ABCD"[pick]


def chat_text(content):
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def swe_turn(messages):
    users = [chat_text(m["content"]) for m in messages if m["role"] == "user"]
    task = users[0] if users else ""
    inst = next((d for k, d in SWE.items() if d["problem_statement"].strip()[:300] in task), None)
    n = sum(m["role"] == "tool" for m in messages)
    if n == 0:
        return "I will look around first.", "ls"
    if inst is None or not ARGS.swe_gold:
        script = ["git diff -- nothing > patch.txt; true", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"]
        return "Nothing to do.", script[min(n - 1, 1)]
    b64 = base64.b64encode(inst["patch"].encode()).decode()
    script = [f"echo {b64} | base64 -d | git apply -v - ",
              "git diff > patch.txt; wc -l patch.txt",
              "head -5 patch.txt",
              "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"]
    return "Applying the fix.", script[min(n - 1, 3)]


async def models(request):
    return web.json_response({"object": "list", "data": [{"id": ARGS.model, "object": "model", "max_model_len": 1048576}]})


async def chat(request):
    global COUNT
    COUNT += 1; mycount = COUNT
    body = await request.json()
    msgs = body["messages"]
    tools = body.get("tools")
    tool_calls = None
    if tools:
        thought, cmd = swe_turn(msgs)
        reasoning = f"(stub reasoning) {thought}"
        content = thought
        tool_calls = [{"index": 0, "id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                       "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]
    else:
        prompt = chat_text(msgs[-1]["content"])
        letter = gpqa_answer(prompt, ARGS.gpqa_accuracy)
        reasoning = "(stub reasoning) Let me think step by step about the options. " * 20
        content = f"The correct option follows from the above.\n\nAnswer: {letter}"
    finish = "tool_calls" if tool_calls else "stop"
    if ARGS.truncate_every and mycount % ARGS.truncate_every == 0 and not tools:
        content, finish = "", "length"
    usage = {"prompt_tokens": 250, "completion_tokens": len((reasoning + content).split()), "total_tokens": 0}
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    rid = "chatcmpl-" + uuid.uuid4().hex
    await asyncio.sleep(ARGS.latency)
    if not body.get("stream"):
        msg = {"role": "assistant", "content": content, "reasoning_content": reasoning, "reasoning": reasoning}
        if tool_calls:
            msg["tool_calls"] = [{k: v for k, v in t.items() if k != "index"} for t in tool_calls]
        return web.json_response({"id": rid, "object": "chat.completion", "created": int(time.time()), "model": ARGS.model,
                                  "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"}); await resp.prepare(request)

    async def send(delta, fin=None, u=None, choices=True):
        o = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": ARGS.model,
             "choices": [{"index": 0, "delta": delta, "finish_reason": fin}] if choices else []}
        if u:
            o["usage"] = u
        await resp.write(f"data: {json.dumps(o)}\n\n".encode())
    await send({"role": "assistant", "content": ""})
    words = reasoning.split(" ")
    for i in range(0, len(words), 8):
        await send({"reasoning": " ".join(words[i:i + 8]) + " "})
    if content:
        await send({"content": content})
    if tool_calls:
        await send({"tool_calls": tool_calls})
    await send({}, fin=finish)
    if (body.get("stream_options") or {}).get("include_usage"):
        await send({}, u=usage, choices=False)
    await resp.write(b"data: [DONE]\n\n")
    return resp

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8099); p.add_argument("--model", default="stub-model")
    p.add_argument("--gpqa-accuracy", type=float, default=0.7); p.add_argument("--swe-gold", action="store_true")
    p.add_argument("--truncate-every", type=int, default=0); p.add_argument("--latency", type=float, default=0.2)
    ARGS = p.parse_args()
    app = web.Application(client_max_size=1 << 30)
    app.add_routes([web.get("/v1/models", models), web.post("/v1/chat/completions", chat)])
    web.run_app(app, host="127.0.0.1", port=ARGS.port, print=lambda *a: None)
