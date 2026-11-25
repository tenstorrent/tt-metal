#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device regression of the image-aware prefix cache keys (DSV41_APC_LITERAL=1, DSV41_APC_IMG_KEYS=1, plugin TT_MM_PREFIX_KEYS=1).
usage: serving_apc_img_keys.py --log /path/to/server.log [--out res.json] [--port 8000]
Hits are read from vLLM's cached-token metric (per request delta) AND from the server log ("APC paged: hit users"). Exit code 0 = every check passes. Standard library + PIL.
"""

import base64
import io
import json
import random
import re
import sys
import time
import urllib.request

A = sys.argv
PORT = int(A[A.index("--port") + 1]) if "--port" in A else 8000
OUT = A[A.index("--out") + 1] if "--out" in A else None
LOG = A[A.index("--log") + 1] if "--log" in A else None
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
LIT = "<｜deepseek_image｜>"  # the literal (fullwidth bars) -> token id 129264, no image attached
VOCAB = "alpha beta gamma delta river stone cloud forest engine window garden bridge market lantern copper meadow harbor violet anchor pencil".split()
RUN = str(int(time.time()))
Q = "What number is written in the image? Answer with the number only."


def words(seed, n):
    r = random.Random(seed)
    return " ".join(r.choice(VOCAB) + str(r.randrange(1000)) for _ in range(n // 2))


def img(num, size=(448, 224)):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size[1] // 2)
    except Exception:
        f = ImageFont.load_default()
    d.text((20, size[1] // 4), str(num), fill=(200, 0, 0), font=f)
    b = io.BytesIO()
    im.save(b, "PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()},
    }


def ask(content=None, salt=None, mt=16, messages=None):
    body = {
        "model": MODEL,
        "messages": messages or [{"role": "user", "content": content}],
        "max_tokens": mt,
        "temperature": 0,
    }
    if salt is not None:
        body["cache_salt"] = salt
    c0, h0, t0 = cached_total(), hits_in_log(), time.time()
    r0 = resumes_in_log()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    c1, h1 = cached_total(), hits_in_log()
    return dict(
        a=d["choices"][0]["message"]["content"],
        n=d["usage"]["prompt_tokens"],
        cached=None if c0 is None else c1 - c0,
        log_hits=h1 - h0,
        s=round(time.time() - t0, 2),
    )


def cached_total():
    try:
        t = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10).read().decode()
    except Exception:
        return None
    return sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines() if l.startswith("vllm:prompt_tokens_cached_total"))


def hits_in_log():
    if not LOG:
        return 0
    try:
        return len(
            re.findall(r"APC paged: hit users|prefix cache: users .* restored at", open(LOG, errors="replace").read())
        )
    except OSError:
        return 0


def resumes_in_log():
    """the hit positions of every 'APC paged: hit users [..] resume at [..]' / host 'restored at N tokens' line so far (evidence of a real hit, not only vLLM's counter)"""
    if not LOG:
        return []
    try:
        t = open(LOG, errors="replace").read()
    except OSError:
        return []
    return re.findall(r"APC paged: hit users \[[^\]]*\] resume at (\[[^\]]*\])|restored at (\d+) tokens", t)


def log_bad():
    if not LOG:
        return []
    t = open(LOG, errors="replace").read()
    return re.findall(r"^.*(?:Traceback|is not contained|lost its reservation|APC paged: no commit).*$", t, re.M)[:10]


res, fails = [], []


def check(name, ok, **kw):
    row = dict(check=name, ok=bool(ok), **kw)
    res.append(row)
    print(row, flush=True)
    if not ok:
        fails.append(row)


def num_of(seed):
    return str(random.Random(seed).randrange(1000, 9999))


# 1. same image repeated: cold then warm hits, always the right answer
nA = num_of(1)
txt = words(11, 3000)
c = [
    {"type": "text", "text": "Background notes:\n" + words(12, 600)},
    img(nA),
    {"type": "text", "text": txt + "\n" + Q},
]
runs = [ask(c, f"r1-{RUN}") for _ in range(3)]
check("repeat_correct", all(nA in r["a"] for r in runs), runs=[r["a"][:20] for r in runs])
check(
    "repeat_warm_hit",
    all((r["cached"] or 0) > 0 or r["log_hits"] > 0 for r in runs[1:]),
    cached=[r["cached"] for r in runs],
    log_hits=[r["log_hits"] for r in runs],
)

# 2. two different images, same text: never a shared hit across the image, both correct
nB = num_of(2)
cB = [c[0], img(nB), c[2]]
rb = ask(cB, f"r1-{RUN}")
check("other_image_correct", nB in rb["a"], answer=rb["a"][:20])
prefix_tokens = 700  # the text before the image is shared; nothing after it may be
check("other_image_no_shared_hit_past_image", (rb["cached"] or 0) <= prefix_tokens, cached=rb["cached"])
ra = ask(c, f"r1-{RUN}")
check(
    "first_image_still_right",
    nA in ra["a"] and (ra["cached"] or 0) > prefix_tokens,
    answer=ra["a"][:20],
    cached=ra["cached"],
)

# 3. text-only prompt with the literal: cold then warm, a real hit, identical output
t3 = [
    {
        "type": "text",
        "text": f"File notes mention {LIT} as a marker. " + words(31, 3000) + "\nRepeat the first word of these notes.",
    }
]
a3 = [ask(t3, f"r3-{RUN}") for _ in range(2)]
check("literal_text_same_output", a3[0]["a"] == a3[1]["a"])
check(
    "literal_text_hits",
    (a3[1]["cached"] or 0) > 0 or a3[1]["log_hits"] > 0,
    cached=a3[1]["cached"],
    log_hits=a3[1]["log_hits"],
)

# 4. image prompt, then a text-only follow-up turn that keeps the image in the history
m1 = [{"role": "user", "content": c}]
r4 = ask(messages=m1, salt=f"r4-{RUN}")
m2 = m1 + [
    {"role": "assistant", "content": r4["a"]},
    {"role": "user", "content": "Add 1 to that number. Answer with the number only."},
]
r4b = ask(messages=m2, salt=f"r4-{RUN}")
check(
    "followup_turn",
    str(int(nA) + 1) in r4b["a"] and (r4b["cached"] or 0) > 0,
    answer=r4b["a"][:20],
    cached=r4b["cached"],
)

# 5. hit edge: a big image (many tokens, 512 boundaries fall inside it); same image, other text after it
nE = num_of(5)
big = img(nE, (1344, 672))
cE1 = [{"type": "text", "text": words(51, 300)}, big, {"type": "text", "text": words(52, 2500) + "\n" + Q}]
cE2 = [{"type": "text", "text": words(51, 300)}, big, {"type": "text", "text": words(53, 2500) + "\n" + Q}]
e1, e2, e3 = ask(cE1, f"r5-{RUN}"), ask(cE2, f"r5-{RUN}"), ask(cE1, f"r5-{RUN}")
check("edge_correct", all(nE in r["a"] for r in (e1, e2, e3)), answers=[r["a"][:20] for r in (e1, e2, e3)])
check("edge_same_prompt_hits", (e3["cached"] or 0) > 0, cached=e3["cached"], n=e1["n"])

# 6. salts: same image prompt, another salt: no hit
s2 = ask(c, f"other-{RUN}")
check("salt_isolated", (s2["cached"] or 0) == 0 and nA in s2["a"], cached=s2["cached"])

# 7. literal in the text AND a real image
nL = num_of(7)
cL = [img(nL), {"type": "text", "text": f"The marker {LIT} is only text. " + words(71, 1500) + "\n" + Q}]
l1, l2 = ask(cL, f"r7-{RUN}"), ask(cL, f"r7-{RUN}")
check("literal_plus_image", nL in l1["a"] and nL in l2["a"], answers=[l1["a"][:20], l2["a"][:20]])

check("server_log_clean", not log_bad(), bad=log_bad())
print(json.dumps({"fails": len(fails), "checks": len(res)}))
if OUT:
    json.dump(res, open(OUT, "w"), indent=1)
sys.exit(1 if fails else 0)
