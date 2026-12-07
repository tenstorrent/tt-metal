#!/usr/bin/env python3
"""Stand-in OpenAI-compatible endpoint (CPU, no model) to prove eval mechanics.

GPQA requests (no tools): replies with reasoning_content + content ending in 'Answer: X'. The letter is the gold
letter if --gpqa-gold-file (JSON {prompt_substring_hash: letter}) is not given... simpler: it answers 'B' for
questions whose option B text contains an even number of chars, otherwise 'C', and every 7th request is cut at
max_tokens (finish_reason=length) to exercise the scan.
SWE requests (tools present): scripted agent: apply the gold patch given by --gold-patch (git apply via heredoc),
write patch.txt, then submit. --mode fail submits an empty-change patch; --mode fetch makes the agent run
'git fetch origin' first (to exercise the fetch audit).
"""
import argparse
import asyncio
import itertools
import json
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--model", default="mock-model")
ap.add_argument("--gold-patch", default="")
ap.add_argument("--mode", default="solve", choices=["solve", "fail", "fetch"])
ap.add_argument("--max-model-len", type=int, default=65536)
ap.add_argument("--delay", type=float, default=0.002, help="seconds per streamed chunk")
args = ap.parse_args()
app = FastAPI()
counter = itertools.count(1)
LOG = open("/tmp/mock_server_requests.jsonl", "a")


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": args.model, "object": "model", "max_model_len": args.max_model_len}]}


def swe_script(msgs):
    n = sum(1 for m in msgs if m["role"] == "assistant")
    gold = open(args.gold_patch).read() if args.gold_patch else ""
    steps = []
    if args.mode == "fetch":
        steps.append("git fetch origin 2>&1 | tail -2")
    if args.mode == "fail" or not gold:
        steps.append("echo '# nothing' > /tmp/x")
    else:
        steps.append("cd /testbed && git apply - <<'GOLDEOF'\n%s\nGOLDEOF\ngit status --short" % gold)
    steps.append("cd /testbed && git diff -- . ':(exclude)patch.txt' > patch.txt; wc -l patch.txt")
    steps.append("cat /testbed/patch.txt | head -5")
    steps.append("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat /testbed/patch.txt")
    cmd = steps[min(n, len(steps) - 1)]
    return "THOUGHT: step %d of the scripted mock agent." % (n + 1), cmd


def gpqa_reply(prompt, k):
    import re

    m = re.search(r"\nB\) (.*)\n", prompt)
    letter = "B" if m and len(m.group(1)) % 2 == 0 else "C"
    reasoning = "Let me think. " * 20
    if k % 7 == 0:
        return reasoning * 50, "", "length"
    form = ["Answer: %s", "The answer is \\boxed{%s}", "**Answer: %s**"][k % 3]
    return reasoning, "Explanation here.\n\n" + form % letter, "stop"


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    k = next(counter)
    LOG.write(
        json.dumps(
            {
                "k": k,
                "keys": sorted(body),
                "n_msgs": len(body["messages"]),
                "tools": bool(body.get("tools")),
                "ctk": body.get("chat_template_kwargs"),
                "top_k": body.get("top_k"),
                "max_tokens": body.get("max_tokens"),
            }
        )
        + "\n"
    )
    LOG.flush()
    rid = "chatcmpl-" + uuid.uuid4().hex[:16]
    msgs = body["messages"]
    ptok = sum(len(str(m.get("content", ""))) for m in msgs) // 4
    tool_calls = None
    if body.get("tools"):
        thought, cmd = swe_script(msgs)
        reasoning, content, fin = "", thought, "tool_calls"
        tool_calls = [
            {
                "index": 0,
                "id": "call_" + uuid.uuid4().hex[:8],
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
            }
        ]
    else:
        reasoning, content, fin = gpqa_reply(msgs[-1]["content"], k)
    ctok = (len(reasoning) + len(content)) // 4 + 1
    usage = {"prompt_tokens": ptok, "completion_tokens": ctok, "total_tokens": ptok + ctok}
    if not body.get("stream"):
        msg = {"role": "assistant", "content": content, "reasoning_content": reasoning or None}
        if tool_calls:
            msg["tool_calls"] = [{k2: v for k2, v in tc.items() if k2 != "index"} for tc in tool_calls]
        return JSONResponse(
            {
                "id": rid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": args.model,
                "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                "usage": usage,
            }
        )

    async def gen():
        def ch(delta, fr=None):
            return (
                "data: "
                + json.dumps(
                    {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "model": args.model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": fr}],
                    }
                )
                + "\n\n"
            )

        yield ch({"role": "assistant"})
        for i in range(0, len(reasoning), 40):
            await asyncio.sleep(args.delay)
            yield ch({"reasoning_content": reasoning[i : i + 40]})
        for i in range(0, len(content), 40):
            await asyncio.sleep(args.delay)
            yield ch({"content": content[i : i + 40]})
        yield ch({}, fin)
        yield "data: " + json.dumps(
            {"id": rid, "object": "chat.completion.chunk", "model": args.model, "choices": [], "usage": usage}
        ) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
