#!/usr/bin/env python3
"""Tiny mock OpenAI chat server (stdlib only) to test the eval tooling without a model or a device.

  python mock_server.py --port 18000 [--oracle gpqa.csv] [--acc 0.7] [--gold-patch FILE] [--fetch] [--log requests.jsonl]

Modes are picked from the request: tools with a `bash` tool -> scripted mini-SWE-agent steps (optionally applies a
gold patch, optionally runs a `git fetch` for the audit test); other tools or a tau2 user prompt -> tau2 turns;
otherwise GPQA: answers 'Answer: X' (correct with probability --acc when --oracle gives the right answer),
with thinking in `reasoning` when enable_thinking is on, and some capped, looping and stray-token replies.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG: dict = {}
LOCK = threading.Lock()


def h(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big") / 2**64


def load_oracle(path: str) -> dict:
    d = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[r["Question"].strip()] = r["Correct Answer"].strip()
    return d


def text_of(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def gpqa_reply(body: dict) -> tuple[str, str, str, int]:
    prompt = text_of(body["messages"][-1])
    m = re.search(r"\n\n(.*)\n\nA\) (.*)\nB\) (.*)\nC\) (.*)\nD\) (.*)$", prompt, re.S)
    letters = "ABCD"
    if not m:
        return "I do not understand.", "", "stop", 20
    q, choices = m.group(1).strip(), [m.group(i).strip() for i in range(2, 6)]
    gold = CFG["oracle"].get(q)
    u = h("gpqa" + prompt)
    if gold is not None and gold in choices:
        right = letters[choices.index(gold)]
    else:
        right = letters[int(u * 4) % 4]
    wrong = [x for x in letters if x != right][int(h("w" + prompt) * 3)]
    pick = right if h("acc" + prompt) < CFG["acc"] else wrong
    kind = h("kind" + prompt)
    think = "Let me think step by step. " + "The relevant quantity is conserved, so we compute it. " * 12
    if kind < 0.07:  # capped, looping
        return (
            "",
            "step " * 5 + ("I should double check the calculation again. " * 400),
            "length",
            body.get("max_tokens", 100),
        )
    if kind < 0.12:  # stray special token in the visible answer
        return f"Reasoning done. <channel|> Answer: {pick}", think, "stop", 300
    if kind < 0.16:  # no answer line
        return "The answer is hard to determine.", think, "stop", 250
    if kind < 0.20:  # markdown variant
        return f"**Answer: {pick}**", think, "stop", 260
    return f"Short explanation.\n\nAnswer: {pick}", think, "stop", 280 + int(u * 400)


def swe_reply(body: dict) -> tuple[str, list, str]:
    msgs = body["messages"]
    n = sum(1 for m in msgs if m.get("role") == "assistant")
    steps = ["cd /testbed && git status --short | head -5; pwd"]
    if CFG["fetch"]:
        steps.append("cd /testbed && git fetch origin 2>&1 | head -3; git log --oneline -1")
    if CFG["gold"]:
        b64 = base64.b64encode(open(CFG["gold"], "rb").read()).decode()
        steps.append(f"cd /testbed && echo {b64} | base64 -d | git apply - && git status --short")
    steps.append("cd /testbed && git diff -- . > patch.txt")
    steps.append("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt")
    cmd = steps[min(n, len(steps) - 1)]
    tc = [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
        }
    ]
    return f"THOUGHT: step {n}. Running a command.", tc, "tool_calls"


def judge_reply(body: dict) -> str:
    import ast

    txt = text_of(body["messages"][-1])
    outs = ast.literal_eval(txt.split("expectedOutcomes:", 1)[1].strip())
    res = [{"expectedOutcome": o, "reasoning": "mock", "metExpectation": True} for o in outs]
    return "```json\n" + json.dumps({"results": res}) + "\n```"  # fenced, like many chat models


def tau2_reply(body: dict) -> tuple[str, list, str]:
    msgs = body["messages"]
    if "expected outcomes" in text_of(msgs[0]):
        return judge_reply(body), [], "stop"
    tools = body.get("tools") or []
    n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
    if (
        "playing the role of" in text_of(msgs[0]).lower() or "role of a customer" in text_of(msgs[0]).lower()
    ):  # user simulator
        if n_asst == 0:
            return "Hi, I need help with my account.", [], "stop"
        if n_asst >= 2:
            return "Thanks, that is all. ###STOP###", [], "stop"
        return "Can you check it for me?", [], "stop"
    had_tool = any(m.get("tool_calls") for m in msgs if m.get("role") == "assistant")
    if not had_tool:
        for t in tools:
            fn = t["function"]
            if not (fn.get("parameters") or {}).get("required"):
                return (
                    "",
                    [
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": "{}"},
                        }
                    ],
                    "tool_calls",
                )
    return "I have looked into it; nothing more is needed.", [], "stop"


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(
                200, {"object": "list", "data": [{"id": CFG["model"], "object": "model", "max_model_len": 262144}]}
            )
        else:
            self._send(200, {"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if CFG["log"]:
            with LOCK, open(CFG["log"], "a") as f:
                d = {k: v for k, v in body.items() if k not in ("messages", "tools")}
                asst = [m for m in body.get("messages", []) if m.get("role") == "assistant"]
                d["_n_messages"] = len(body.get("messages", []))
                d["_n_tools"] = len(body.get("tools") or [])
                d["_assistant_keys"] = sorted({k for m in asst for k in m})
                d["_assistant_with_reasoning"] = sum(
                    1 for m in asst if m.get("reasoning") or m.get("reasoning_content")
                )
                f.write(json.dumps(d) + "\n")
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "not found"})
        tools = body.get("tools") or []
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking", False)
        reasoning, finish, ntok = "", "stop", 50
        tool_calls = None
        if any(t["function"]["name"] == "bash" for t in tools):
            content, tool_calls, finish = swe_reply(body)
            reasoning = "I should run the next command." if thinking else ""
        elif (
            tools
            or "customer" in text_of(body["messages"][0]).lower()
            or "simulat" in text_of(body["messages"][0]).lower()
        ):
            content, tool_calls, finish = tau2_reply(body)
            reasoning = "Consider what to do." if thinking else ""
        else:
            content, reasoning_, finish, ntok = gpqa_reply(body)
            reasoning = reasoning_ if thinking else ""
        if CFG["delay"]:
            time.sleep(CFG["delay"])
        msg = {"role": "assistant", "content": content or None}
        if reasoning:
            msg["reasoning"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
        pt = sum(len(text_of(m)) for m in body["messages"]) // 4
        self._send(
            200,
            {
                "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", CFG["model"]),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ntok, "total_tokens": pt + ntok},
            },
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--model", default="google/gemma-4-12B-it")
    ap.add_argument("--oracle")
    ap.add_argument("--acc", type=float, default=0.7)
    ap.add_argument("--gold-patch")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--delay", type=float, default=0.0)
    a = ap.parse_args()
    CFG.update(
        model=a.model,
        oracle=load_oracle(a.oracle) if a.oracle else {},
        acc=a.acc,
        gold=a.gold_patch,
        fetch=a.fetch,
        log=a.log,
        delay=a.delay,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"mock on 127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
