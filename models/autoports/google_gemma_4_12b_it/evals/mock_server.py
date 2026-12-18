#!/usr/bin/env python
"""Tiny OpenAI-compatible mock (chat completions) for dry runs. python mock_server.py [port] [mode]
mode=gpqa: replies 'Answer: A'. mode=agent: scripted bash tool-style replies for mini-swe-agent (echo then submit)."""
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = sys.argv[2] if len(sys.argv) > 2 else "gpqa"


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
        msg = {"role": "assistant", "content": text, "reasoning_content": "thinking..."}
        r = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model"),
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
        out = json.dumps(r).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8999), H).serve_forever()
