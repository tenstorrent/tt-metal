#!/usr/bin/env python3
"""Stand-in OpenAI-compatible server for validating the eval runners without a device or a model.

GPQA prompts: answers by a per-question hash (known in advance, see gpqa_expected()), in several answer formats,
with a `reasoning` field like vLLM's reasoning parser, and a truncated (finish_reason=length) reply for some.
DeepSWE prompts (tool-call or text mode): a scripted agent, MOCK_AGENT=oracle applies the dataset's reference patch
then submits; MOCK_AGENT=noop submits at once; MOCK_AGENT=bad runs a few commands then submits an empty tree.
--ctx-limit N makes requests with prompt+max_tokens > N fail like vLLM does (exercises max_tokens clamping).
"""
import argparse
import base64
import hashlib
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

STATE = {}


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def gpqa_outcome(question_text):
    """0 wrong letter, 1 truncated (no answer), 2/3/4 correct in three different formats."""
    return h(question_text) % 5


def gpqa_expected(qs, make_prompt):
    """Expected score for the mock over a question list (independent of the runner's parsing)."""
    ok = 0
    for q in qs:
        p, gold = make_prompt(q)
        ok += gpqa_outcome(p) in (2, 3, 4)
    return ok


def load_gpqa():
    if "gpqa" not in STATE:
        import gpqa_run

        qs = gpqa_run.load_questions("gpqa198")
        STATE["gpqa"] = {gpqa_run.make_prompt(q)[0]: (q, gpqa_run.make_prompt(q)[1]) for q in qs}
    return STATE["gpqa"]


def load_deepswe():
    if "ds" not in STATE:
        import deepswe_run

        _, tasks = deepswe_run.load_tasks()
        STATE["ds"] = tasks
    return STATE["ds"]


def count_tokens(msgs):
    return sum(len(json.dumps(m)) for m in msgs) // 4


def reply_gpqa(body, prompt):
    q, gold = load_gpqa()[prompt]
    o = gpqa_outcome(prompt)
    wrong = "ABCD".replace(gold, "")[h(prompt) % 3]
    reasoning = "Let me think step by step about " + q["question"][:60] + ". " + "Hmm. " * (h(prompt) % 50)
    if o == 1:
        return dict(content="I was still working on it when", reasoning=reasoning, finish="length")
    letter = wrong if o == 0 else gold
    fmt = {
        0: "Answer: {}",
        2: "Answer: {}",
        3: "Reasoning summary.\n\n**Answer:** {}",
        4: "The solution follows.\n\nAnswer: $\\boxed{{{}}}$",
    }[o]
    # also put a decoy "Answer: X" earlier in the content for o==2: the last one must win
    text = ("Answer: " + wrong + "\nOn reflection, ... \n" if o == 2 else "") + fmt.format(letter)
    return dict(content=text, reasoning=reasoning, finish="stop")


def find_task(user_text):
    for tid, t in load_deepswe().items():
        if t["problem_statement"][:200] in user_text:
            return t
    return None


def reply_agent(body, tools_mode):
    msgs = body["messages"]
    user = next(m for m in msgs if m["role"] == "user")["content"]
    task = find_task(user if isinstance(user, str) else json.dumps(user))
    mode = STATE["agent"]
    n_assist = sum(1 for m in msgs if m["role"] == "assistant")
    steps = []
    if mode == "oracle" and task is not None:
        b = base64.b64encode(task["reference_patch"].encode()).decode()
        chunks = [b[i : i + 60000] for i in range(0, len(b), 60000)]
        steps.append("cd /app && git status --short | head -5; ls | head -20")
        steps += [f"printf %s '{c}' >> /tmp/ref.b64" for c in chunks]
        steps.append(
            "cd /app && base64 -d /tmp/ref.b64 > /tmp/ref.patch && git apply --whitespace=nowarn /tmp/ref.patch && git status --short"
        )
    elif mode == "bad":
        steps += ["cd /app && ls", "cd /app && git log --oneline | head -3"]
    steps.append("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    cmd = steps[min(n_assist, len(steps) - 1)]
    thought = f"THOUGHT: step {n_assist + 1}/{len(steps)} of the scripted mock agent."
    reasoning = "mock reasoning " * (1 + n_assist)
    if tools_mode:
        return dict(
            content=thought,
            reasoning=reasoning,
            finish="tool_calls",
            tool_calls=[
                {
                    "id": "call_" + uuid.uuid4().hex[:8],
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                }
            ],
        )
    return dict(content=f"{thought}\n\n```mswea_bash_command\n{cmd}\n```", reasoning=reasoning, finish="stop")


class Handler(BaseHTTPRequestHandler):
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
            return self._send(
                200,
                {
                    "object": "list",
                    "data": [{"id": STATE["model"], "object": "model", "max_model_len": STATE["ctx"] or 1048576}],
                },
            )
        self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with STATE["lock"]:
            STATE["requests"].append(
                {k: v for k, v in body.items() if k != "messages"} | {"n_messages": len(body["messages"])}
            )
        if body.get("model") != STATE["model"]:
            return self._send(404, {"error": {"message": "model not found"}})
        ptoks = count_tokens(body["messages"])
        mt = body.get("max_tokens")
        if STATE["ctx"] and mt and ptoks + mt > STATE["ctx"]:
            return self._send(
                400,
                {
                    "error": {
                        "message": f"This model's maximum context length is {STATE['ctx']} tokens. However, you requested {mt} output tokens and your prompt contains at least {ptoks} input tokens, for a total of {ptoks+mt} tokens."
                    }
                },
            )
        time.sleep(STATE["delay"])
        first_user = next((m for m in body["messages"] if m["role"] == "user"), {"content": ""})
        text = first_user["content"] if isinstance(first_user["content"], str) else json.dumps(first_user["content"])
        if text in load_gpqa() if STATE["gpqa_on"] else False:
            r = reply_gpqa(body, text)
        else:
            r = reply_agent(body, bool(body.get("tools")))
        msg = {"role": "assistant", "content": r["content"], "reasoning": r["reasoning"]}
        if r.get("tool_calls"):
            msg["tool_calls"] = r["tool_calls"]
        out = {
            "id": "chatcmpl-" + uuid.uuid4().hex[:12],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": STATE["model"],
            "choices": [{"index": 0, "message": msg, "finish_reason": r["finish"]}],
            "usage": {
                "prompt_tokens": ptoks,
                "completion_tokens": len(r["content"]) // 3 + len(r["reasoning"]) // 3,
                "total_tokens": ptoks + len(r["content"]) // 3,
            },
        }
        self._send(200, out)


def serve(port, model, agent="oracle", ctx=0, delay=0.0, gpqa=True):
    STATE.update(model=model, agent=agent, ctx=ctx, delay=delay, lock=threading.Lock(), requests=[], gpqa_on=gpqa)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--model", default=C.EXPECTED_MODEL)
    ap.add_argument("--agent", default="oracle", choices=["oracle", "noop", "bad"])
    ap.add_argument("--ctx-limit", type=int, default=0)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--no-gpqa", action="store_true")
    a = ap.parse_args()
    s = serve(a.port, a.model, a.agent, a.ctx_limit, a.delay, not a.no_gpqa)
    print(f"mock on 127.0.0.1:{a.port} model={a.model} agent={a.agent}", flush=True)
    s.serve_forever()
