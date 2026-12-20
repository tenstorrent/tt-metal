#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device regression test (needs a running DSV4.1 server with image input on, http://127.0.0.1:8000): a long prompt with ONE image whose placeholder span is hit
by a prefill piece end must be served, not stop the engine (vision gate V6).

Customer crash 12-20 (0.27.0; present since the P image path landed): vLLM rolls a piece that would end inside an image span back to the span's first token, an
arbitrary offset off the 512 grid; P stopped there and the next piece started off the grid: ``AssertionError: column-sharded key slab: the chunk's first entry 58653
must be a multiple of 32 x 8`` (p_store), raised inside the engine loop, which stopped the container. The crash needs the image start off the 512 grid AND a piece end
(a multiple of the step, 5,120) inside the span [start, start + 602) of a 1008 x 1008 image (24 x 24 grid).

The image is placed at a sweep of offsets below each 5,120-multiple (9,000-token prompts: below 5,120; 125,000-token prompts: below 117,760, the customer's 117,306), tokens
placed by the server's own usage.prompt_tokens (a text-only probe gives tokens per filler word). Every case must answer HTTP 200 with the answer text, and /health must be 200
at the end (the engine survived). ``--big`` adds a prompt of 362,775 tokens with the image at ~117,306 (the customer's exact shape).

usage: serving_long_image_roll.py [--out res.json] [--port 8000] [--big]       exit code 0 = every case passes (prints 'RESULT PASS' / 'RESULT FAIL')
Standard library + PIL only.
"""
import base64
import io
import json
import random
import sys
import time
import urllib.request

PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
BIG = "--big" in sys.argv
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
VOCAB = "alpha beta gamma delta river stone cloud forest engine window garden bridge market lantern copper meadow harbor violet anchor pencil".split()
SPAN = 602  # image placeholder tokens of a 1008 x 1008 image


def words(seed, n):
    r = random.Random(seed)
    return " ".join(r.choice(VOCAB) + str(r.randrange(1000)) for _ in range(n))


def image(num):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (1008, 1008), (255, 255, 255))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 300)
    except Exception:
        f = ImageFont.load_default()
    d.text((120, 300), str(num), fill=(200, 0, 0), font=f)
    b = io.BytesIO()
    im.save(b, "PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()},
    }


def post(content, salt, mt=8):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": mt,
        "temperature": 0,
        "cache_salt": salt,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    return d, time.time() - t0


def health():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=30).status
    except Exception:
        return 0


def probe_tokens_per_word():
    n = 4000
    d, _ = post([{"type": "text", "text": words(7, n)}], f"long-image-probe-{int(time.time())}", mt=1)
    return d["usage"]["prompt_tokens"] / n


def case(tpw, off, total, k):
    """image first token near ``off``, ``total`` tokens in all"""
    pre = words(100 + k, max(1, int(off / tpw)))
    suf = words(900 + k, max(1, int((total - off - SPAN) / tpw)))
    content = [{"type": "text", "text": pre}, image(k % 10), {"type": "text", "text": suf}]
    d, dt = post(content, f"long-image-{off}-{total}-{k}-{int(time.time())}")
    return d, dt


def main():
    tpw = probe_tokens_per_word()
    print(f"tokens per filler word {tpw:.3f}", flush=True)
    cases = []
    for k, off in enumerate(
        (4560, 4660, 4760, 4860, 4960, 5060)
    ):  # (a 5,120 piece end inside the span for every offset > 4,518, off the 512 grid)
        cases.append((off, 9000))
    for k, off in enumerate((117200, 117306, 117420, 117540, 117660)):  # (117,760 = 23 x 5,120)
        cases.append((off, 125000))
    if BIG:
        cases.append((117306, 362775))
    res, ok = [], True
    for k, (off, total) in enumerate(cases):
        try:
            d, dt = case(tpw, off, total, k)
            txt = d["choices"][0]["message"]["content"]
            good = (
                bool(txt) and d["usage"]["completion_tokens"] > 0 and d["usage"].get("prompt_tokens", 0) > total * 0.9
            )
            res.append(
                dict(
                    off=off,
                    total=total,
                    prompt_tokens=d["usage"]["prompt_tokens"],
                    s=round(dt, 1),
                    ok=good,
                    answer=txt[:40],
                )
            )
        except Exception as e:  # noqa: BLE001
            res.append(dict(off=off, total=total, ok=False, error=f"{type(e).__name__}: {str(e)[:200]}"))
        ok &= res[-1]["ok"]
        print(f"CASE image at ~{off} of ~{total}: {'ok' if res[-1]['ok'] else 'FAIL'} {res[-1]}", flush=True)
        if not res[-1]["ok"]:
            break
    h = health()
    ok &= h == 200
    print(f"/health after the cases: {h}", flush=True)
    if OUT:
        json.dump(dict(cases=res, health=h, ok=ok), open(OUT, "w"), indent=1)
    print(
        "RESULT PASS" if ok else "RESULT FAIL",
        f"({sum(1 for r in res if r['ok'])}/{len(cases)} cases, health {h})",
        flush=True,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
