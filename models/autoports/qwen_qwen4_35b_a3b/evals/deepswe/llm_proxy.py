#!/usr/bin/env python3
"""Host-side relay between the DeepSWE task proxies (squid) and the vLLM server. Stdlib only.

Why it exists
- Server restarts: the decode server can hang about once per several hours and a watchdog restarts it (minutes).
  mini-swe-agent's own retry gives up after ~6 min (10 attempts, 4-60 s backoff) and the trial fails. The relay
  holds the agent's call and retries it against the upstream with backoff for up to --retry-window seconds
  (default 1800) while the server is down, so a restart costs the agent wall time, not the task.
  Retried: connection refused/reset/closed, per-attempt timeout, HTTP 502/503/504 and 500. Never retried: 4xx
  (a 400 "maximum context length" must reach litellm as ContextWindowExceededError: running out of context is a
  fail in the card's setup, as in run B).
- Per-call log (--log, JSONL): conversation key and task, prompt / completion / cached tokens, latency, hold
  and retry time, finish reason, response id (joins to the trajectory and the server's response log).
- Metrics (--metrics-log, JSONL, every --metrics-interval s): the server's /metrics counters that matter for
  served speed (running/waiting, KV usage, prefix-cache queries/hits, preemptions, prompt/generation tokens) plus
  the relay's view of live conversations and their context sizes.
- Optional KV admission gate (--kv-budget TOKENS, 0 = off): a call is held while the live conversations' last
  known contexts plus this call's estimate exceed the budget, so concurrent long contexts do not evict each
  other's cached prefixes (run B: 3 agents at 150-260K on a 530K pool -> every turn a cold 70-110 s prefill that
  stalls all rows). The oldest live conversation is always admitted (no deadlock). Hold time is logged per call;
  it counts against the agent's wall-time limit.

Run: python3 llm_proxy.py --listen 172.17.0.1:8100 --upstream http://127.0.0.1:8000 --log calls.jsonl
     --metrics-log metrics.jsonl --tasks-dir <deep-swe-repo>/tasks [--kv-budget 1000000]
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

A = None
LOG_LOCK = threading.Lock()
STATE = threading.Condition()
CONVS = {}  # key -> {"first": t, "last": t, "ctx": tokens, "inflight": n, "held": bool, "task": str, "calls": n}
TASKS = {}  # normalized instruction prefix -> task id
HOP = {
    "connection",
    "keep-alive",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def now():
    return time.time()


def log(path, rec):
    with LOG_LOCK, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_tasks(d):
    if d and os.path.isdir(d):
        for t in os.listdir(d):
            p = os.path.join(d, t, "instruction.md")
            if os.path.isfile(p):
                TASKS[" ".join(open(p).read().split())[:200]] = t


def msg_text(m):
    c = m.get("content")
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def conv_key(peer, req):
    msgs = req.get("messages") or []
    first_user = next((msg_text(m) for m in msgs if m.get("role") == "user"), "")
    flat = " ".join(first_user.split())
    task = next((v for k, v in TASKS.items() if k in flat), None)
    h = hashlib.sha1((peer + "\0" + first_user[:4000]).encode()).hexdigest()[:12]
    return h, task


def upstream_conn(timeout):
    u = urlparse(A.upstream)
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)


def forward(method, path, body, headers, attempt_timeout):
    """One attempt. Returns (status, headers, body) or raises OSError/http.client errors."""
    c = upstream_conn(attempt_timeout)
    try:
        c.request(method, path, body=body, headers=headers)
        r = c.getresponse()
        data = r.read()
        return r.status, [(k, v) for k, v in r.getheaders() if k.lower() not in HOP], data
    finally:
        c.close()


def forward_retrying(method, path, body, headers, attempt_timeout):
    """Retry while the server is down or erroring with 5xx, up to --retry-window s after the first failure."""
    first_fail = None
    attempts = 0
    wait = A.backoff_min
    last_err = None
    while True:
        attempts += 1
        try:
            st, hd, data = forward(method, path, body, headers, attempt_timeout)
            if st < 500:
                return st, hd, data, attempts, (now() - first_fail if first_fail else 0.0), last_err
            last_err = f"HTTP {st}: {data[:300]!r}"
        except (OSError, http.client.HTTPException, socket.timeout) as e:
            last_err = f"{type(e).__name__}: {e}"
        t = now()
        first_fail = first_fail or t
        if t - first_fail > A.retry_window:
            msg = json.dumps(
                {
                    "error": {
                        "message": f"llm_proxy: upstream unavailable for {A.retry_window} s: {last_err}",
                        "type": "server_error",
                        "code": 503,
                    }
                }
            ).encode()
            return 503, [("Content-Type", "application/json")], msg, attempts, t - first_fail, last_err
        log(A.log, {"ts": t, "event": "retry", "path": path, "attempt": attempts, "err": last_err, "wait": wait})
        time.sleep(wait)
        wait = min(A.backoff_max, wait * 2)


def ctx_estimate(key, nbytes):
    c = CONVS.get(key)
    if not c or not c.get("bytes"):
        return int(nbytes / A.bytes_per_token)
    return int(c["ctx"] + max(0, nbytes - c["bytes"]) / A.bytes_per_token)


def live(t):
    return {k: c for k, c in CONVS.items() if c["inflight"] > 0 or t - c["last"] < A.idle_s}


def admit(key, est):
    """Block until the call may go upstream. Returns hold seconds."""
    t0 = now()
    with STATE:
        c = CONVS[key]
        if A.kv_budget <= 0:
            return 0.0
        c["held"] = True
        while True:
            t = now()
            lv = live(t)
            oldest = min(lv, key=lambda k: lv[k]["first"]) if lv else key
            others = sum(v["ctx"] for k, v in lv.items() if k != key and not v["held"])
            if key == oldest or others + est <= A.kv_budget:
                c["held"] = False
                return now() - t0
            STATE.wait(timeout=5)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, st, hd, data):
        self.send_response(st)
        for k, v in hd:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _path(self):
        # squid forwards absolute-form URLs ("http://host:port/v1/..."); keep the path only
        p = urlparse(self.path)
        return (p.path or "/") + (("?" + p.query) if p.query else "")

    def do_GET(self):
        st, hd, data, *_ = forward_retrying("GET", self._path(), None, {}, 60)
        self._send(st, hd, data)

    def do_POST(self):
        t0 = now()
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        path = self._path()
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            req = {}
        peer = self.headers.get("X-Forwarded-For", "").split(",")[0].strip() + "|" + self.client_address[0]
        key, task = conv_key(peer, req)
        with STATE:
            c = CONVS.setdefault(
                key,
                {"first": t0, "last": t0, "ctx": 0, "bytes": 0, "inflight": 0, "held": False, "task": task, "calls": 0},
            )
            est = ctx_estimate(key, len(body))
            c["inflight"] += 1
            c["last"] = t0
        hold = admit(key, est)
        t1 = now()
        st, hd, data, attempts, retry_s, err = forward_retrying("POST", path, body, headers, A.attempt_timeout)
        t2 = now()
        rec = {
            "ts": t0,
            "event": "call",
            "conv": key,
            "task": task,
            "peer": peer,
            "path": path,
            "status": st,
            "hold_s": round(hold, 2),
            "upstream_s": round(t2 - t1, 3),
            "retry_s": round(retry_s, 1),
            "attempts": attempts,
            "req_bytes": len(body),
            "n_messages": len(req.get("messages") or []),
            "est_ctx": est,
        }
        if attempts > 1 or st >= 400:
            rec["err"] = err or data[:500].decode("utf-8", "replace")
        try:
            resp = json.loads(data)
            u = resp.get("usage") or {}
            ch = (resp.get("choices") or [{}])[0]
            rec.update(
                {
                    "id": resp.get("id"),
                    "prompt_tokens": u.get("prompt_tokens"),
                    "completion_tokens": u.get("completion_tokens"),
                    "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "finish_reason": ch.get("finish_reason"),
                    "n_tool_calls": len((ch.get("message") or {}).get("tool_calls") or []),
                }
            )
        except (ValueError, AttributeError, IndexError):
            pass
        with STATE:
            c = CONVS[key]
            c["inflight"] -= 1
            c["last"] = now()
            c["calls"] += 1
            if rec.get("prompt_tokens") is not None:
                c["ctx"] = rec["prompt_tokens"] + (rec.get("completion_tokens") or 0)
                c["bytes"] = len(body)
            STATE.notify_all()
        log(A.log, rec)
        self._send(st, hd, data)


METRIC_RE = re.compile(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$")
KEEP = (
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "gpu_cache_usage_perc",
    "prefix_cache_queries",
    "prefix_cache_hits",
    "num_preemptions",
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
)


def metrics_loop():
    while True:
        t = now()
        rec = {"ts": t}
        try:
            st, _, data = forward("GET", "/metrics", None, {}, 10)
            vals = {}
            for line in data.decode("utf-8", "replace").splitlines():
                m = METRIC_RE.match(line)
                if m and any(k in m.group(1) for k in KEEP) and not m.group(1).endswith("_created"):
                    name = m.group(1)[5:]
                    vals[name] = vals.get(name, 0.0) + float(m.group(3))
            rec["server"] = vals
        except Exception as e:  # noqa: BLE001
            rec["server_err"] = f"{type(e).__name__}: {e}"
        with STATE:
            lv = live(t)
            rec["live"] = {
                k: {
                    "task": v["task"],
                    "ctx": v["ctx"],
                    "inflight": v["inflight"],
                    "held": v["held"],
                    "calls": v["calls"],
                }
                for k, v in lv.items()
            }
            rec["live_ctx_sum"] = sum(v["ctx"] for v in lv.values())
        log(A.metrics_log, rec)
        time.sleep(A.metrics_interval)


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--listen", default="172.17.0.1:8100", help="host:port (docker0 address: reachable by the task proxies)"
    )
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--log", required=True)
    ap.add_argument("--metrics-log", required=True)
    ap.add_argument("--metrics-interval", type=float, default=30)
    ap.add_argument("--tasks-dir", default="")
    ap.add_argument("--retry-window", type=float, default=1800, help="s of upstream failure tolerated per call")
    ap.add_argument("--backoff-min", type=float, default=5)
    ap.add_argument("--backoff-max", type=float, default=60)
    ap.add_argument("--attempt-timeout", type=float, default=5400, help="s per upstream attempt (a hung server)")
    ap.add_argument("--kv-budget", type=int, default=0, help="tokens; 0 = no admission gate")
    ap.add_argument("--idle-s", type=float, default=600, help="a conversation silent this long is no longer live")
    ap.add_argument("--bytes-per-token", type=float, default=3.0)
    A = ap.parse_args()
    load_tasks(A.tasks_dir)
    h, p = A.listen.rsplit(":", 1)
    threading.Thread(target=metrics_loop, daemon=True).start()
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer((h, int(p)), H)
    log(A.log, {"ts": now(), "event": "start", "args": vars(A), "n_tasks_known": len(TASKS)})
    print(f"llm_proxy on {A.listen} -> {A.upstream}; {len(TASKS)} tasks known; kv_budget {A.kv_budget}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
