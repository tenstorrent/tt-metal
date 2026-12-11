# SPDX-License-Identifier: Apache-2.0
"""Served image-input smoke (workstream V, check C2) against a live QWEN4_VISION=1 server (greedy, thinking off).

  python tools/vision_served_smoke.py --url http://127.0.0.1:8000 --out smoke.json [--images ~/qwen4_work/vision/ref/images]

Checks (each PASS/FAIL in the summary):
  qa        each synthetic image (ref/images) answered with its expected keywords (reads the image at all)
  warm      the same image request twice (second = prefix-cache hit) -> identical text
  nofalse   two different images behind the same text, B after A -> B equals B cold (after /reset_prefix_cache):
            no prefix hit across different images
  turn2     a 2-turn conversation whose 2nd turn adds a second image -> equals the same conversation sent cold
  split     ~1.5K words of text before the big table image (a scheduler chunk ends inside the image at the default
            2048-token budget) -> expected keywords, and equal to the same request after a reset
  mixed     4 image + 8 text requests concurrently -> each image answer has its keywords; text answers equal their
            solo answers (greedy; a mismatch is reported with the first differing character, not failed outright:
            batch composition may flip near ties)
/reset_prefix_cache needs VLLM_SERVER_DEV_MODE=1 (tools/serve_run.sh sets it).
"""

import argparse
import base64
import concurrent.futures as cf
import json
import os
import time
import urllib.request

CASES = {  # image, question, keywords (all must appear, case-insensitive)
    "chart": ("img0_chart.png", "Which day had the most orders, and how many?", ["thu", "41"]),
    "text": ("img1_text.png", "Which port does the server listen on?", ["8431"]),
    "shapes": ("img2_shapes.png", "How many red circles are there? Answer with a number.", ["3"]),
    "table": ("img3_table.png", "Which region had the highest Q4 value, and what was it?", ["east", "230"]),
    "tall": ("img4_tall.png", "List the colors of the stripes from top to bottom.", ["red", "orange", "purple"]),
}
TEXTS = [
    "Name three prime numbers greater than 50.",
    "Write one sentence about the moon.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Translate 'good morning' into French.",
    "What is the capital of Canada?",
    "Spell 'necessary' backwards.",
    "Name the largest planet in the solar system.",
]


class Client:
    def __init__(self, url, model, max_tokens):
        self.url, self.max_tokens = url.rstrip("/"), max_tokens
        self.model = model or json.load(urllib.request.urlopen(self.url + "/v1/models"))["data"][0]["id"]

    def chat(self, messages, max_tokens=None):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens or self.max_tokens,
                "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}  # fmt: skip
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})  # fmt: skip
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as f:
            r = json.load(f)
        return r["choices"][0]["message"].get("content") or "", r.get("usage", {}), time.time() - t0

    def reset(self):
        req = urllib.request.Request(self.url + "/reset_prefix_cache", b"", method="POST")
        with urllib.request.urlopen(req, timeout=120) as f:
            f.read()


def img_part(path):
    b = base64.b64encode(open(path, "rb").read()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}


def user(parts):
    return {"role": "user", "content": parts}


def has(text, kws):
    t = text.lower()
    return all(k in t for k in kws)


def first_diff(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return None if a == b else n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--images", default=os.path.expanduser(os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/ref/images"))
    ap.add_argument("--max-tokens", type=int, default=160)  # 48 cut verbose correct answers (thinking off still explains first)
    ap.add_argument("--skip", default="")
    ap.add_argument("--long-words", type=int, default=0, help="C3: > 0 adds the long checks (~1.3 tokens per word)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = Client(a.url, a.model, a.max_tokens)
    skip = set(filter(None, a.skip.split(",")))
    res, log = {}, []

    def q(name, extra_text=""):
        f, question, kws = CASES[name]
        return [user([img_part(os.path.join(a.images, f)), {"type": "text", "text": extra_text + question}])], kws

    def rec(check, ok, **kw):
        res.setdefault(check, True)
        res[check] = res[check] and bool(ok)
        log.append(dict(check=check, ok=bool(ok), **kw))
        print(f"[{check}] {'PASS' if ok else 'FAIL'} {json.dumps(kw, default=str)[:300]}", flush=True)

    if "qa" not in skip:
        for name in CASES:
            m, kws = q(name)
            out, usage, dt = c.chat(m)
            rec("qa", has(out, kws), case=name, out=out, usage=usage, s=round(dt, 2))
    if "warm" not in skip:
        c.reset()
        m, _ = q("chart")
        o1 = c.chat(m)
        o2 = c.chat(m)
        rec("warm", o1[0] == o2[0], cold=o1[0], warm=o2[0], s=[round(o1[2], 2), round(o2[2], 2)])
    if "nofalse" not in skip:
        common = "Look at the picture carefully. "
        mA = [user([img_part(os.path.join(a.images, "img0_chart.png")), {"type": "text", "text": common + "Describe it."}])]
        mB = [user([img_part(os.path.join(a.images, "img3_table.png")), {"type": "text", "text": common + "Describe it."}])]
        c.reset()
        b_cold = c.chat(mB)[0]
        c.reset()
        c.chat(mA)
        b_after = c.chat(mB)[0]
        rec("nofalse", b_cold == b_after, b_cold=b_cold, b_after_a=b_after, diff_at=first_diff(b_cold, b_after))
    if "turn2" not in skip:
        m1, _ = q("chart")
        c.reset()
        a1 = c.chat(m1)[0]
        m2 = m1 + [{"role": "assistant", "content": a1},
                   user([img_part(os.path.join(a.images, "img4_tall.png")),
                         {"type": "text", "text": "Now this image: list the colors of the stripes from top to bottom."}])]  # fmt: skip
        warm = c.chat(m2)[0]
        c.reset()
        cold = c.chat(m2)[0]
        rec("turn2", warm == cold and has(warm, ["red", "purple"]), warm=warm, cold=cold, diff_at=first_diff(warm, cold))
    if "split" not in skip:
        filler = " ".join(f"Note {i}: this line is background text and can be ignored." for i in range(150)) + "\n"
        f, question, kws = CASES["table"]
        m = [user([{"type": "text", "text": filler}, img_part(os.path.join(a.images, f)), {"type": "text", "text": question}])]
        c.reset()
        o1, u1, _ = c.chat(m)
        c.reset()
        o2 = c.chat(m)[0]
        rec("split", has(o1, kws) and o1 == o2, out=o1, again=o2, prompt_tokens=u1.get("prompt_tokens"))
    if "mixed" not in skip:
        solo = [c.chat([user([{"type": "text", "text": t}])])[0] for t in TEXTS]
        jobs = [("img", n) for n in ("chart", "table", "tall", "text")] + [("txt", i) for i in range(len(TEXTS))]

        def run(j):
            if j[0] == "img":
                m, kws = q(j[1])
                return j, c.chat(m)[0], kws
            return j, c.chat([user([{"type": "text", "text": TEXTS[j[1]]}])])[0], None

        with cf.ThreadPoolExecutor(len(jobs)) as ex:
            outs = list(ex.map(run, jobs))
        for j, out, kws in outs:
            if j[0] == "img":
                rec("mixed", has(out, kws), job=j, out=out)
            else:
                d = first_diff(out, solo[j[1]])
                log.append(dict(check="mixed_text", job=j, equal=d is None, diff_at=d, out=out, solo=solo[j[1]]))
                print(f"[mixed_text] {j} equal={d is None} diff_at={d}", flush=True)
    if a.long_words:  # C3: image before / after a long text; the answer needs the image (and, after, the text)
        words = " ".join(f"Record {i}: the archive entry is unremarkable." for i in range(a.long_words // 6))
        f, question, kws = CASES["table"]
        m = [user([{"type": "text", "text": words + "\n"}, img_part(os.path.join(a.images, f)), {"type": "text", "text": question}])]
        o, u, dt = c.chat(m)
        rec("long_img_last", has(o, kws), out=o, prompt_tokens=u.get("prompt_tokens"), s=round(dt, 1))
        key = f"The secret code is {7919 * 3}."
        m = [user([img_part(os.path.join(a.images, f)), {"type": "text", "text": words + " " + key + " " + words
                                                         + "\nWhat is the secret code? Then: " + question}])]  # fmt: skip
        o, u, dt = c.chat(m, max_tokens=64)
        rec("long_img_first", has(o, kws + [str(7919 * 3)]), out=o, prompt_tokens=u.get("prompt_tokens"), s=round(dt, 1))
    json.dump(dict(summary=res, log=log), open(a.out, "w"), indent=1, default=str)
    print(json.dumps(res))
    return 0 if all(res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
