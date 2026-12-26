# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible mock of the served model, to test the eval pipeline without the device.

It serves /v1/models and /v1/chat/completions (plain and streaming, reasoning field, tool calls). It answers
multiple-choice questions with "Answer: A" and drives both agents through two steps.

--gold <mode>: for Harbor tasks it plays the reference solution (SWE-bench Pro patch through the bash tool,
Terminal-Bench solve.sh through Terminus 2 keystrokes), so a passing verdict tests the whole chain including the
patch capture and the official regrade. Testing only.
--fault: every third reply carries a defect (stray token, loop, cut at the cap, foreign text), to test scan.py.
"""

import argparse
import asyncio
import base64
import json
import time
import tomllib
import uuid

import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

import common as C

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def gold_solutions():
    """[(instruction prefix, kind, shell script)] of the chosen tasks."""
    lists = C.load_json(C.TASKLISTS)
    out = []
    for kind, tasks in (("swe", lists["swe"]["main"] + lists["swe"]["short"]), ("tb", lists["tb"]["main"])):
        for t in tasks:
            d = C.DATASET_DIRS[kind] / t["id"]
            text = (d / "instruction.md").read_text().strip()
            if kind == "swe":
                patch = json.loads((d / "tests" / "config.json").read_text())["patch"]
                b = base64.b64encode((patch.rstrip("\n") + "\n").encode()).decode()
                script = f"cd /app && echo {b} | base64 -d > /tmp/gold.diff && git apply -v /tmp/gold.diff"
            else:
                # short lines: a terminal in canonical mode cuts a line at 4096 characters
                b = base64.encodebytes((d / "solution" / "solve.sh").read_bytes()).decode()
                script = f"base64 -d > /tmp/solve.sh <<'B64'\n{b}B64\nbash /tmp/solve.sh; echo GOLD_$((1+1))_DONE"
            out.append((text[:400], kind, script))
    return out


def reply_for(body, cfg, gold):
    messages = body.get("messages") or []
    text = lambda m: m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
    user = next((text(m) for m in messages if m.get("role") == "user"), "")
    step = sum(m.get("role") == "assistant" for m in messages)
    script = next((s for prefix, _, s in gold if prefix in user), None) if gold else None
    reasoning = "Let me think about this step by step. "
    content, calls = "", []
    if body.get("tools"):
        name = body["tools"][0]["function"]["name"]
        command = (script or "ls -la") if step == 0 else SUBMIT
        content = "Running the next command."
        calls = [{"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": {"name": name, "arguments": json.dumps({"command": command})}}]
    elif '"commands"' in user or "keystrokes" in user:  # Terminus 2
        seen = "".join(text(m) for m in messages if m.get("role") == "user")  # the marker shows once
        done = step > 0 and (not script or "GOLD_2_DONE" in seen or step > 60)
        if step == 0:
            commands = [{"keystrokes": (script or "ls -la") + "\n", "duration_sec": 60 if script else 1}]
        else:  # wait for the reference solution to finish
            commands = [] if done else [{"keystrokes": "", "duration_sec": 60}]
        content = json.dumps({"analysis": "mock", "plan": "mock", "commands": commands, "task_complete": done})
    else:
        content = "The options were considered in turn.\nAnswer: A"
    return content, reasoning, calls


def make_app(cfg):
    gold = gold_solutions() if cfg.gold else []
    count = [0]

    async def models(request):
        return JSONResponse({"object": "list", "data": [{"id": cfg.model, "object": "model", "max_model_len": cfg.context}]})

    async def version(request):
        return JSONResponse({"version": "mock"})

    async def chat(request):
        body = await request.json()
        content, reasoning, calls = reply_for(body, cfg, gold)
        finish = "tool_calls" if calls else "stop"
        count[0] += 1
        if cfg.fault and count[0] % 3 == 0:
            kind = (count[0] // 3) % 4
            if kind == 0:
                content += " </think:opensource> <tool_call:opensource>"
            elif kind == 1:
                content += " again and again and again." * 200
            elif kind == 2:
                finish = "length"
            else:
                content += " 这是一个错误的输出 �"
        prompt_tokens = len(json.dumps(body.get("messages"))) // 4
        out_tokens = max(1, (len(content) + len(reasoning) + len(json.dumps(calls))) // 4)
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": out_tokens, "total_tokens": prompt_tokens + out_tokens}
        rid = "chatcmpl-" + uuid.uuid4().hex
        base = {"id": rid, "created": int(time.time()), "model": cfg.model}
        delay = out_tokens / cfg.tps if cfg.tps else 0
        if not body.get("stream"):
            await asyncio.sleep(delay)
            message = {"role": "assistant", "content": content, "reasoning": reasoning}
            if calls:
                message["tool_calls"] = calls
            return JSONResponse(
                {**base, "object": "chat.completion", "usage": usage, "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
            )

        async def stream():
            def chunk(delta, reason=None):
                c = {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
                return f"data: {json.dumps(c)}\n\n"

            yield chunk({"role": "assistant"})
            for key, value in (("reasoning", reasoning), ("content", content)):
                for i in range(0, len(value), 64):
                    await asyncio.sleep(delay * 64 / max(1, len(content) + len(reasoning)))
                    yield chunk({key: value[i : i + 64]})
            for i, call in enumerate(calls):
                yield chunk({"tool_calls": [{"index": i, **call}]})
            yield chunk({}, finish)
            if (body.get("stream_options") or {}).get("include_usage"):
                yield f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return Starlette(
        routes=[Route("/v1/models", models), Route("/version", version), Route("/v1/chat/completions", chat, methods=["POST"])]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default="tencent/Hy4.1-flash")
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--tps", type=float, default=0, help="simulated output tokens/s per request (0: instant)")
    p.add_argument("--gold", action="store_true")
    p.add_argument("--fault", action="store_true")
    a = p.parse_args()
    uvicorn.run(make_app(a), host=a.host, port=a.port, log_level="warning")
