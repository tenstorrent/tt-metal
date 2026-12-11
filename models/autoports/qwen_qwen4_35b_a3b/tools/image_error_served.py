# SPDX-License-Identifier: Apache-2.0
"""Served check (coordinator Q4.3): bad image inputs -> 4xx (never 5xx), and the server still answers afterwards.
Cases = tools/image_error_probe.py's (data URLs + http URLs served from a local 127.0.0.1 http.server the vLLM server
fetches), plus 'oversize_kwargs': a 6000x6000 image with request mm_processor_kwargs max_pixels 32 MP (over the
encoder's largest bucket: must be 400, the engine must stay alive). Ends with a normal image request (must be 200).
Run: python tools/image_error_served.py --url http://127.0.0.1:8000 [--out f.json]"""

import argparse
import http.server
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_error_probe as P  # noqa: E402


def chat(url, model, image_url, extra=None, timeout=600):
    body = {"model": model, "max_tokens": 8, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}},
                                                      {"type": "text", "text": "What color is this?"}]}]}  # fmt: skip
    body.update(extra or {})
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            r = json.load(f)
        return 200, (r["choices"][0]["message"].get("content") or "")[:60], time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:160], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model = json.load(urllib.request.urlopen(a.url + "/v1/models"))["data"][0]["id"]
    ok = P.png(640, 480)
    P.H.files = {"ok": ok, "big": P.bomb_png(20000, 20000)}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), P.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    b64 = lambda d, m="image/png": f"data:{m};base64," + P.base64.b64encode(d).decode()  # noqa: E731
    cases = [
        ("ok_data_url", b64(ok), None, 200), ("ok_http", base + "/ok", None, 200),
        ("1x1", b64(P.png(1, 1)), None, 200), ("aspect_1000", b64(P.png(2, 2000)), None, 400),
        ("bad_base64", "data:image/png;base64,@@@", None, 400), ("not_an_image", b64(b"hello"), None, 400),
        ("truncated_png", b64(ok[: len(ok) // 2]), None, 400), ("svg", b64(b"<svg/>", "image/svg+xml"), None, 400),
        ("no_scheme", "foo/bar.png", None, 400), ("file_url", "file:///etc/hostname", None, 400),
        ("http_404", base + "/404", None, 422), ("http_500", base + "/500", None, 422),
        ("http_429", base + "/429", None, 422), ("http_html", base + "/html", None, 400),
        ("http_truncated", base + "/trunc", None, 422), ("http_refused", "http://127.0.0.1:9/x.png", None, 422),
        ("bomb_400MP", base + "/big", None, 400),
        ("oversize_kwargs", b64(P.png(6000, 6000)), {"mm_processor_kwargs": {"max_pixels": 33554432}}, 400),
        ("after_all_ok", b64(ok), None, 200),
    ]  # fmt: skip
    res, bad = {}, []
    for name, u, extra, want in cases:
        st, msg, dt = chat(a.url, model, u, extra)
        good = st == want or (want >= 400 and 400 <= st < 500)
        res[name] = dict(status=st, want=want, ok=good, s=round(dt, 2), msg=msg)
        print(f"{'PASS' if good else 'FAIL'} {name:16s} {st} (want {want}) {dt:.1f}s {msg[:100]!r}", flush=True)
        if not good:
            bad.append(name)
    print("RESULT", "ALL PASS" if not bad else f"FAIL {bad}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    srv.shutdown()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
