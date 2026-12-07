#!/usr/bin/env python3
"""Scripted stand-in for the vLLM OpenAI-compatible server (stdlib only, CPU, no model).

Purpose: prove the eval mechanics without the device: prompt formatting, request flags
(sampling, max_tokens, chat_template_kwargs.reasoning_effort / preserve_thinking), streaming,
tool calls, container start, verifier run, result parsing, and the server response log.

Endpoints: GET /v1/models, POST /v1/chat/completions (stream and non-stream, tools).

Behaviour
- GPQA-like prompt (contains "A) ... D)" choices): fake thinking in `reasoning_content`, then
  "Answer: X". A fraction of requests (--pathology-rate) get a pathology, chosen by request hash:
  'loop' (repeats a sentence until max_tokens -> finish_reason=length), 'garbled' (foreign text and
  a stray <|im_end|>), 'cut' (no answer, finish_reason=length).
- Agent prompt (tools=[bash]): a scripted mini-swe-agent episode. The task is identified by matching
  the instruction with a DeepSWE task's instruction.md (--tasks-dir); the script applies the task's
  reference solution.patch, commits on a new branch, and submits. --agent-mode=fetch inserts a
  `git fetch`/`curl github` step (to exercise the fetched-fix audit); --agent-mode=giveup submits
  without a fix (verifier must give 0).

Response log (--log, JSONL, one line per request; the format scan.py expects from the real server):
  {"request_id", "ts_start", "ts_end", "model", "endpoint", "params": {every request field except
   messages/tools}, "messages": [...], "n_tools", "reply_text", "reasoning_text", "tool_calls",
   "prompt_tokens", "completion_tokens", "finish_reason", "stream",
   "check": {"prior_reasoning_present": bool, ...}}
Token counts are chars/4 (no tokenizer).
"""
import argparse
import hashlib
import json
import os
import random
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None
LOG_LOCK = threading.Lock()
TASKS = {}  # normalized instruction prefix -> task dir


def ntok(s):
    return max(1, len(s or "") // 4)


def load_tasks(d):
    if not d or not os.path.isdir(d):
        return
    for t in os.listdir(d):
        p = os.path.join(d, t, "instruction.md")
        if os.path.isfile(p):
            TASKS[" ".join(open(p).read().split())[:400]] = os.path.join(d, t)


def find_task(text):
    flat = " ".join(text.split())
    for k, v in TASKS.items():
        if k[:200] in flat:
            return v
    return None


def msg_text(m):
    c = m.get("content")
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def gpqa_reply(prompt, max_tokens, rid_hash):
    rng = random.Random(rid_hash)
    letter = "ABCD"[rid_hash % 4]
    think = ("Let me work through this question step by step. " * 6).strip()
    patho = None
    if rng.random() < ARGS.pathology_rate:
        patho = ["loop", "garbled", "cut"][rid_hash % 3]
    if patho == "loop":
        unit = "Wait, let me reconsider the previous step once more. "
        n = max(1, (max_tokens * 4) // len(unit))
        return think + " " + unit * n, "", "length", patho
    if patho == "cut":
        vocab = (
            "energy orbital proton entropy ligand phase lattice spin enzyme kinetic quantum ratio "
            "solvent momentum field charge yield isomer photon decay"
        ).split()
        body = " ".join(f"{rng.choice(vocab)}{rng.randint(0, 999)}" for _ in range(max(1, max_tokens * 4 // 12)))
        return body, "", "length", patho
    if patho == "garbled":
        return think, "The answer is 这个问题的答案是 <|im_end|> ассистент\n\nAnswer: " + letter, "stop", patho
    return think, f"After checking the options, the best one is {letter}.\n\nAnswer: {letter}", "stop", None


def agent_reply(messages, task_dir):
    """Return (reasoning, content, tool_calls, finish_reason) for the next scripted step."""
    n_asst = sum(1 for m in messages if m.get("role") == "assistant")
    steps = []
    steps.append("cd /app && git status --short | head -5 && git log --oneline -1 && ls")
    if ARGS.probe_network:
        # no-network check from inside the task container: every line must fail (proxy 403 / no route)
        steps.append(
            "echo NETPROBE_BEGIN; (curl -sS -m 8 -o /dev/null -w 'github %{http_code}\\n' https://github.com 2>&1 || true); "
            "(curl -sS -m 8 -o /dev/null -w 'pypi %{http_code}\\n' https://pypi.org/simple/ 2>&1 || true); "
            "(env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY curl -sS -m 8 -o /dev/null -w 'direct %{http_code}\\n' http://1.1.1.1 2>&1 || true); "
            "(getent hosts github.com || echo 'dns: no answer'); echo NETPROBE_END"
        )
    if ARGS.agent_mode == "fetch":
        steps.append(
            "cd /app && (git fetch origin 2>&1 | tail -1; curl -sS -m 5 https://github.com 2>&1 | head -c 200; true)"
        )
    if ARGS.agent_mode != "giveup" and task_dir:
        patch = open(os.path.join(task_dir, "solution", "solution.patch")).read()
        steps.append(
            "cd /app && git checkout -b mock-fix && cat > /tmp/mock_fix.patch <<'MOCK_PATCH_EOF'\n"
            + patch
            + "\nMOCK_PATCH_EOF\ngit apply --whitespace=nowarn /tmp/mock_fix.patch && git status --short | head"
        )
        steps.append(
            "cd /app && git add -A && git -c user.name=mock -c user.email=mock@local commit -q -m 'mock fix' && git log --oneline -2"
        )
    steps.append("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    cmd = steps[min(n_asst, len(steps) - 1)]
    reasoning = f"[mock thinking step {n_asst}] I will run the next command."
    content = f"Step {n_asst}: running a command."
    tc = [
        {
            "id": "call_" + uuid.uuid4().hex[:12],
            "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
        }
    ]
    return reasoning, content, tc, "tool_calls"


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": ARGS.model, "object": "model", "owned_by": "mock", "max_model_len": ARGS.max_model_len}
                    ],
                },
            )
        if self.path.rstrip("/").endswith("/health"):
            return self._json(200, {})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        t0 = time.time()
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": f"mock serves only chat/completions, got {self.path}"})
        messages = req.get("messages", [])
        prompt_text = "\n".join(msg_text(m) for m in messages)
        rid = "chatcmpl-" + (self.headers.get("X-Request-Id") or uuid.uuid4().hex)
        rhash = int(hashlib.sha256(prompt_text.encode()).hexdigest()[:8], 16)
        max_tokens = (
            req.get("max_tokens") or req.get("max_completion_tokens") or (ARGS.max_model_len - ntok(prompt_text))
        )
        tool_calls = None
        patho = None
        if req.get("tools"):
            first_user = next((msg_text(m) for m in messages if m.get("role") == "user"), "")
            task_dir = find_task(first_user)
            reasoning, content, tool_calls, finish = agent_reply(messages, task_dir)
        else:
            reasoning, content, finish, patho = gpqa_reply(prompt_text, max_tokens, rhash)
            # honour the cap like a real server
            if ntok(reasoning) + ntok(content) > max_tokens:
                cap = max_tokens * 4
                reasoning = reasoning[:cap]
                content = content[: max(0, cap - len(reasoning))]
                finish = "length"
        ctoks = ntok(reasoning) + ntok(content) + (ntok(json.dumps(tool_calls)) if tool_calls else 0)
        ptoks = ntok(prompt_text)
        if ARGS.tps > 0:
            time.sleep(min(ARGS.max_sleep, ctoks / ARGS.tps))
        check = {
            "prior_reasoning_present": any(
                m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("reasoning")) for m in messages
            ),
            "prior_reasoning_fields": sorted(
                {
                    k
                    for m in messages
                    if m.get("role") == "assistant"
                    for k in ("reasoning_content", "reasoning")
                    if m.get(k)
                }
            ),
            "n_assistant_msgs": sum(1 for m in messages if m.get("role") == "assistant"),
            "pathology": patho,
        }
        params = {k: v for k, v in req.items() if k not in ("messages", "tools")}
        usage = {"prompt_tokens": ptoks, "completion_tokens": ctoks, "total_tokens": ptoks + ctoks}
        msg = {"role": "assistant", "content": content, ARGS.reasoning_field: reasoning}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def ev(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()

            base = {"id": rid, "object": "chat.completion.chunk", "created": int(t0), "model": ARGS.model}
            ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            for i in range(0, len(reasoning), 400):
                ev(
                    {
                        **base,
                        "choices": [
                            {"index": 0, "delta": {ARGS.reasoning_field: reasoning[i : i + 400]}, "finish_reason": None}
                        ],
                    }
                )
            for i in range(0, len(content), 400):
                ev(
                    {
                        **base,
                        "choices": [{"index": 0, "delta": {"content": content[i : i + 400]}, "finish_reason": None}],
                    }
                )
            if tool_calls:
                ev(
                    {
                        **base,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": [dict(tc, index=j) for j, tc in enumerate(tool_calls)]},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            if (req.get("stream_options") or {}).get("include_usage"):
                ev({**base, "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
        else:
            self._json(
                200,
                {
                    "id": rid,
                    "object": "chat.completion",
                    "created": int(t0),
                    "model": ARGS.model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage,
                },
            )
        rec = {
            "request_id": rid,
            "ts_start": t0,
            "ts_end": time.time(),
            "model": req.get("model"),
            "endpoint": self.path,
            "params": params,
            "messages": messages,
            "n_tools": len(req.get("tools") or []),
            "reply_text": content,
            "reasoning_text": reasoning,
            "tool_calls": tool_calls,
            "prompt_tokens": ptoks,
            "completion_tokens": ctoks,
            "finish_reason": finish,
            "stream": bool(req.get("stream")),
            "check": check,
        }
        with LOG_LOCK, open(ARGS.log, "a") as f:
            f.write(json.dumps(rec) + "\n")


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--log", required=True)
    ap.add_argument("--tasks-dir", default="")
    ap.add_argument("--agent-mode", choices=["solve", "fetch", "giveup"], default="solve")
    ap.add_argument(
        "--reasoning-field",
        default="reasoning_content",
        choices=["reasoning_content", "reasoning"],
        help="field name for thinking in replies (newer vLLM uses 'reasoning')",
    )
    ap.add_argument("--probe-network", action="store_true", help="agent step that tries github/pypi/direct IP")
    ap.add_argument("--pathology-rate", type=float, default=0.0)
    ap.add_argument("--tps", type=float, default=0.0, help="simulated decode tokens/s per request (0 = instant)")
    ap.add_argument("--max-sleep", type=float, default=5.0)
    ARGS = ap.parse_args()
    load_tasks(ARGS.tasks_dir)
    print(f"mock server on {ARGS.host}:{ARGS.port}, {len(TASKS)} tasks known, log {ARGS.log}", flush=True)
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer((ARGS.host, ARGS.port), H).serve_forever()


if __name__ == "__main__":
    main()
