# SPDX-License-Identifier: Apache-2.0
"""CPU probe (no server, no device): which HTTP status would vLLM return for bad image inputs?
Runs each case through vLLM's MediaConnector (fetch + decode) and the checkpoint's HF image processor (resize /
patching), maps the raised exception with vLLM's own create_error_response. Fetch cases use a local http.server
(127.0.0.1 only). Target (coordinator Q4.3): 400/422 for every client-caused image error, never 500.
Run: vllm_env/bin/python tools/image_error_probe.py [--ckpt HF_SNAPSHOT]"""

import argparse
import base64
import http.server
import io
import json
import os
import threading
import time

from PIL import Image


def png(w, h, mode="RGB"):
    b = io.BytesIO()
    Image.new(mode, (w, h), 128 if mode == "L" else (120, 30, 200)[: len(mode)] if mode != "1" else 1).save(b, "PNG")
    return b.getvalue()


def bomb_png(w, h):  # a tiny file that declares a huge image (1-bit, compresses to almost nothing)
    b = io.BytesIO()
    Image.new("1", (w, h)).save(b, "PNG", optimize=True)
    return b.getvalue()


class H(http.server.BaseHTTPRequestHandler):
    files = {}

    def log_message(self, *a):
        pass

    def do_GET(self):  # noqa: N802
        p = self.path
        if p == "/404":
            self.send_error(404)
        elif p == "/500":
            self.send_error(500)
        elif p == "/429":
            self.send_error(429)
        elif p == "/slow":
            time.sleep(8)
            self.send_response(200)
            self.end_headers()
        elif p == "/html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html>not an image</html>")
        elif p == "/trunc":
            d = H.files["ok"]
            self.send_response(200)
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            self.wfile.write(d[: len(d) // 2])  # connection closes early
        elif p in ("/ok", "/big"):
            d = H.files[p[1:]]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            self.wfile.write(d)
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.expanduser(
        "~/qwen4_runner/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"))
    ap.add_argument("--max-pixels", type=int, default=8388608)
    ap.add_argument("--out", default=None)
    ap.add_argument("--async", dest="use_async", action="store_true", help="fetch_image_async (the server's path)")
    ap.add_argument("--patch", action="store_true", help="install tt/media_errors.py first")
    ap.add_argument("--only", default=None, help="comma list of case names")
    a = ap.parse_args()

    from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
    if a.patch:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "media_errors", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tt", "media_errors.py"))
        me = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(me)
        me.install()
    from vllm.multimodal.media.connector import MediaConnector

    ok = png(640, 480)
    H.files = {"ok": ok, "big": bomb_png(20000, 20000)}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(a.ckpt, trust_remote_code=True)
    ip = proc.image_processor

    def b64(d, mime="image/png"):
        return f"data:{mime};base64," + base64.b64encode(d).decode()

    gif = io.BytesIO()
    Image.new("P", (64, 64)).save(gif, "GIF")
    cmyk = io.BytesIO()
    Image.new("CMYK", (64, 64)).save(cmyk, "JPEG")
    i16 = io.BytesIO()
    Image.new("I;16", (64, 64)).save(i16, "PNG")
    cases = {
        "ok_data_url": b64(ok),
        "ok_http": base + "/ok",
        "1x1": b64(png(1, 1)),
        "2x2000_aspect": b64(png(2, 2000)),
        "8x4000_aspect": b64(png(16, 4000)),
        "rgba": b64(png(64, 64, "RGBA")),
        "gray": b64(png(64, 64, "L")),
        "gif": b64(gif.getvalue(), "image/gif"),
        "cmyk_jpeg": b64(cmyk.getvalue(), "image/jpeg"),
        "png_16bit": b64(i16.getvalue()),
        "bad_base64": "data:image/png;base64,@@@not-base64@@@",
        "not_an_image": b64(b"hello world, definitely not a png"),
        "truncated_png": b64(ok[: len(ok) // 2]),
        "svg_mime": b64(b"<svg xmlns='http://www.w3.org/2000/svg'/>", "image/svg+xml"),
        "text_mime": b64(b"hi", "text/plain"),
        "no_scheme": "foo/bar.png",
        "ftp_url": "ftp://example.invalid/x.png",
        "file_url": "file:///etc/hostname",
        "http_404": base + "/404",
        "http_500": base + "/500",
        "http_429": base + "/429",
        "http_html": base + "/html",
        "http_truncated": base + "/trunc",
        "http_timeout": base + "/slow",
        "http_refused": "http://127.0.0.1:9/x.png",
        "http_bad_host": "http://nonexistent.invalid/x.png",
        "bomb_400MP": base + "/big",
    }
    if a.only:
        cases = {k: v for k, v in cases.items() if k in a.only.split(",")}
    res = {}
    conn = MediaConnector()
    import asyncio

    loop = asyncio.new_event_loop()
    for name, url in cases.items():
        stage, st = "fetch", None
        t0 = time.time()
        try:
            if a.use_async:  # one loop for all cases (vLLM caches its aiohttp session per loop)
                img = loop.run_until_complete(conn.fetch_image_async(url))
            else:
                img = conn.fetch_image(url)
            img = getattr(img, "media", img)  # MediaWithBytes -> PIL image (what the processor gets)
            stage = "processor"
            out = ip(images=[img], return_tensors="pt", max_pixels=a.max_pixels)
            st = dict(status=200, tokens=int(out["image_grid_thw"].prod()) // 4)
        except BaseException as e:  # noqa: BLE001
            r = create_error_response(e)
            st = dict(status=r.error.code, stage=stage, exc=type(e).__name__, msg=str(e)[:120])
        st["s"] = round(time.time() - t0, 2)
        res[name] = st
        print(f"{name:16s} {json.dumps(st)}", flush=True)
    bad = {k: v for k, v in res.items() if v["status"] >= 500}
    print("5xx:", sorted(bad) or "none")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    srv.shutdown()


if __name__ == "__main__":
    main()
