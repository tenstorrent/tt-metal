#!/usr/bin/env python3
"""mock_server_v1.py (dry run of the serve-spec windows, CPU only): an OpenAI-shaped stand-in for the spec server that writes the SAME log lines the real adapter does (``[qwen4-fact]``, bind / prefix / round / release),
AL 3 on every lane, a prefix hit for a repeated long prompt.  ``mock_server_v1.py LOG`` serves 127.0.0.1:8000; SIGTERM logs the clean-shutdown line and exits.  Answers every chat with 'Answer: A'."""
import hashlib
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG, lock, lanes, seen, state = (
    sys.argv[1],
    threading.Lock(),
    list(range(int(os.environ.get("MOCK_B", "4")))),
    set(),
    dict(rnd=0, calls=0),
)
logf = open(LOG, "a", buffering=1)


def log(s):
    with lock:
        logf.write(f"INFO 12-15 00:00:00 adapter.py:1] {s}\n")


view = lambda al: dict(
    banks=8, per_bank=4_000_000_000, allocated=al, free=4_000_000_000 - al, largest_free=1
)  # noqa: E731
for what, al, tr, kw in (
    ("model_built", 3_000_000_000, 0, dict(pool_layers=10, pages=int(os.environ.get("MOCK_PAGES", "14160")))),
    ("drafter_built", 3_070_000_000, 0, {}),
    ("prefix_ready", 3_700_000_000, 0, dict(budget=dict(headroom=1))),
    ("model_traces", 3_700_000_000, 700, {}),
    ("drafter_traces", 3_700_000_000, 900, {}),
):
    log(
        "[qwen4-fact] "
        + json.dumps(
            dict(
                what=what,
                DRAM=view(al),
                TRACE=dict(banks=8, per_bank=1000, allocated=tr, free=1000 - tr, largest_free=1),
                L1=view(1),
                L1_SMALL=view(1),
                **kw,
            )
        )
    )


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj, raw=None):
        b = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/metrics":
            self.send(
                200, None, b"vllm:spec_decode_num_drafts_total 10\nvllm:spec_decode_num_accepted_tokens_total 20\n"
            )
        else:
            self.send(200, dict(status="ok"))

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key = hashlib.sha256(json.dumps(req["messages"], sort_keys=True).encode()).hexdigest()[:8]
        n = len(json.dumps(req["messages"])) // 4
        n_tok = min(int(req.get("max_tokens") or 32), 48)
        with lock:
            lane = lanes.pop(0) if lanes else 0
            state["calls"] += 1
            hit = n >= 1000 and key in seen
            seen.add(key)
        log(
            f"[qwen4] bind call={state['calls']} row=1/1 slot={lane} lane={lane} pair=0 n={n} digest={key} round={state['rnd']} live_before=[]"
        )
        if hit:
            log(
                f"[qwen4] prefix call={state['calls']} row=1/1 lane={lane} pair=0 n={n} hit={(n // 128) * 128} digest={key}"
            )
        for _ in range(-(-n_tok // 3)):
            state["rnd"] += 1
            log(f"[qwen4] round {state['rnd']} live lanes [np.int64({lane})] committed {{np.int64({lane}): 3}}")
        log(f"[qwen4] release slot={lane} lane={lane} tag=s1 round={state['rnd']}")
        with lock:
            lanes.append(lane)
        msg = dict(content="Answer: A", reasoning_content="")
        self.send(
            200,
            dict(
                choices=[dict(message=msg, finish_reason="stop")],
                usage=dict(
                    completion_tokens=n_tok,
                    prompt_tokens=n,
                    prompt_tokens_details=dict(cached_tokens=(n // 128) * 128 if hit else 0),
                ),
            ),
        )


def stop(*_):
    log("[qwen4] release_persistent_capture: done")
    logf.flush()
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()
