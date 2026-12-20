#!/usr/bin/env python
"""Tiny OpenAI-compatible mock (chat completions) for dry runs. python mock_server.py [port] [mode]
mode=gpqa: replies 'Answer: A'. mode=agent: scripted bash tool-style replies for mini-swe-agent (echo then submit).
mode=mmlupro: 'Answer: B'. mode=aime: '\\boxed{277}' (problem 1's answer). mode=mrcr: the hash the last user turn asks to
prepend + a short text. mode=bbeh: cycles BBEH answer formats ('The answer is: (A)', bold list, boxed number, no prefix).
In mmlupro/aime/mrcr/bbeh every 5th request instead returns a truncated reply with finish_reason
'length' (exercises the cap / no-answer paths)."""
import itertools
import json
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = sys.argv[2] if len(sys.argv) > 2 else "gpqa"
COUNT = itertools.count(1)
BBEH_I = itertools.count(0)
BBEH = [
    "Working through the options.\nThe answer is: (A)",
    "The final answer is: **yes, no, yes**.\nThat is my reasoning.",
    "Counting gives 6.\n\nThe answer is: $\\boxed{6}$",
    "I could not reach a conclusion.",
]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"object": "list", "data": [{"id": "mock", "object": "model"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        text = "I think step by step.\nAnswer: A"
        if MODE == "agent":
            n = len(body["messages"])
            cmd = (
                "git diff -- . > patch.txt" if n <= 2 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"
            )
            text = "THOUGHT: mock step\n\n```mswea_bash_command\n" + cmd + "\n```"
        finish = "stop"
        if MODE == "mmlupro":
            text = "Let me think.\nAnswer: B"
        elif MODE == "aime":
            text = "So the result is \\boxed{277}."
        elif MODE == "mrcr":
            m = re.findall(r"[Pp]repend (\S+) to", body["messages"][-1]["content"])
            text = (m[-1] if m else "") + "A mock reply about the requested topic."
        elif MODE == "bbeh":
            text = BBEH[next(BBEH_I) % len(BBEH)]
        if MODE in ("mmlupro", "aime", "mrcr", "bbeh"):
            keys = ("temperature", "top_p", "top_k", "max_tokens", "chat_template_kwargs")
            print(json.dumps({k: body.get(k) for k in keys}), flush=True)  # the setup the runner really sends
        if MODE in ("mmlupro", "aime", "mrcr", "bbeh") and next(COUNT) % 5 == 0:
            text, finish = "I am still thinking", "length"
        msg = {"role": "assistant", "content": text, "reasoning_content": "thinking..."}
        r = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model"),
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": len(json.dumps(body["messages"])) // 4,
                "completion_tokens": 20,
                "total_tokens": 120,
            },
        }
        out = json.dumps(r).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8999), H).serve_forever()
