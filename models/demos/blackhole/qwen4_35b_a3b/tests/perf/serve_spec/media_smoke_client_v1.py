#!/usr/bin/env python3
"""Media smoke client: one request of each media mix against the served B=8/K=3 spec server.

Cases: text, one image, one video (4 frames), image + video, two images.  Every case must
answer HTTP 200 with a non-empty choice; the verdict JSON carries the per-case status, the
finish reason and the usage (prompt tokens, so the media actually entered the prompt).
Exit 0 = every case passed; 8 = a case failed or a request timed out.
"""

import argparse
import base64
import io
import json
import sys
import time
import urllib.request

from PIL import Image


def png_bytes(rgb):
    img = Image.new("RGB", (64, 64), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def jpeg_b64(rgb):
    img = Image.new("RGB", (64, 64), rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


RED, GREEN, BLUE, YELLOW = (255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 255, 0)
IMG_RED = f"data:image/png;base64,{png_bytes(RED)}"
IMG_BLUE = f"data:image/png;base64,{png_bytes(BLUE)}"
# the video wire format: one data URL whose base64 payload is the frames' base64 JPEGs joined by commas
VIDEO_4FRAMES = "data:video/jpeg;base64," + ",".join(jpeg_b64(c) for c in (RED, GREEN, BLUE, YELLOW))


def cases():
    text_part = {"type": "text", "text": "Answer with one word: what is this?"}
    return [
        ("text", [{"type": "text", "text": "Say the word OK and nothing else."}]),
        ("image", [{"type": "image_url", "image_url": {"url": IMG_RED}}, text_part]),
        (
            "video",
            [{"type": "video_url", "video_url": {"url": VIDEO_4FRAMES}}, text_part],
        ),
        (
            "image_video",
            [
                {"type": "image_url", "image_url": {"url": IMG_RED}},
                {"type": "video_url", "video_url": {"url": VIDEO_4FRAMES}},
                text_part,
            ],
        ),
        (
            "two_images",
            [
                {"type": "image_url", "image_url": {"url": IMG_RED}},
                {"type": "image_url", "image_url": {"url": IMG_BLUE}},
                text_part,
            ],
        ),
    ]


def run(url, name, content, req_s):
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 8,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=req_s) as r:
            code, payload = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {
            "case": name,
            "http": e.code,
            "error": e.read().decode(errors="replace"),
        }
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        return {"case": name, "http": 0, "error": f"connection: {e!r}"}
    if time.time() - t0 > req_s:
        return {"case": name, "http": code, "error": "timeout"}
    choice = (payload.get("choices") or [{}])[0]
    text = choice.get("message", {}).get("content", "")
    usage = payload.get("usage") or {}
    return {
        "case": name,
        "http": code,
        "answer": text,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--req-s", type=int, default=600)
    a = ap.parse_args()
    results = []
    for name, content in cases():
        r = run(a.url, name, content, a.req_s)
        results.append(r)
        err = r.get("error")
        print(
            f"CASE {name}: http={r.get('http')} answer={r.get('answer', '')!r} prompt_tokens={r.get('prompt_tokens')}",
            flush=True,
        )
        if err:
            print(f"ERROR {name}: {err}", flush=True)
    ok = all(r.get("http") == 200 and r.get("answer") for r in results)
    verdict = {"pass": ok, "cases": results}
    with open(a.out, "w") as f:
        json.dump(verdict, f, indent=1)
    print("MEDIA SMOKE:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 8)


if __name__ == "__main__":
    main()
