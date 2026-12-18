"""Build golden texts (prompt + model-written continuation by the fp32 reference) and per-layer goldens.
Usage: python make_goldens.py gen   -> writes goldens/texts/<name>.json (token ids + role mask)
       python make_goldens.py gold  -> writes goldens/<name>.safetensors + <name>.json
role mask: 0 = system/user/prompt, 1 = model-written, 2 = tool output."""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from ref_model import *
from safetensors.torch import save_file
from transformers import AutoTokenizer

torch.set_num_threads(12)
G = "/home/ttuser/bringup-gemma4-12b-p300/goldens"
tok = AutoTokenizer.from_pretrained(SNAP)
STOP = {1, 106, 50}  # eos, <turn|>, and generation_config's third eos
TOOL_END = tok.convert_tokens_to_ids("<tool_call|>")


def sample(lg, gen):
    lg = lg.float()
    v, ix = torch.topk(lg, 64)
    p = torch.softmax(v, -1)
    cp = torch.cumsum(p, -1)
    keep = (cp - p) < 0.95
    p = p * keep
    p /= p.sum()
    return ix[torch.multinomial(p, 1, generator=gen)].item()


@torch.no_grad()
def generate(m, ids, max_new, gen, stop_extra=(), cache=None, pos=0):
    """Continue ids [P] (tokens not yet in cache) by sampling; returns new ids, cache, pos."""
    cache = cache or m.new_cache()
    lg, cache = m.forward(torch.tensor(ids), cache, pos, head_rows=torch.tensor([len(ids) - 1]))
    pos += len(ids)
    new = []
    for _ in range(max_new):
        t = sample(lg[-1], gen)
        new.append(t)
        if t in STOP or t in stop_extra:
            break
        lg, cache = m.forward(torch.tensor([t]), cache, pos)
        pos += 1
    return new, cache, pos


GPQA = """Answer the following multiple-choice question. Think carefully, then give the final answer as "Answer: X".

A student prepares a 0.10 M solution of a weak monoprotic acid HA with Ka = 1.8e-5 at 25 C. Which expression best approximates the pH of the solution, and what is its value?
A) pH = 1.0, because the acid is dissociated completely
B) pH = 2.87, from [H+] = sqrt(Ka * C)
C) pH = 4.74, because pH = pKa
D) pH = 5.74, from [H+] = Ka * C"""

CODE = """Here is a bug report for our small LRU cache module.

```python
class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key):
        if key not in self.data:
            return None
        self.order.append(key)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.order.remove(key)
        elif len(self.data) >= self.capacity:
            oldest = self.order.pop(0)
            del self.data[oldest]
        self.data[key] = value
        self.order.append(key)
```

Bug: after `get` the order list contains duplicate keys, so eviction removes the wrong entries and `data` can lose keys that were just used. Please explain the root cause and give a unified diff patch that fixes it, plus a short pytest test."""

MATH = """A train leaves station A at 9:00 traveling 60 km/h toward station B, 300 km away. A second train leaves B at 10:00 toward A at 90 km/h. At what time do they meet, and how far from A? Show the reasoning."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command in the repo and return stdout.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]
TOOL_OUT1 = """src/config.py:12:DEFAULT_TIMEOUT = 30
src/config.py:41:def load_config(path):
src/client.py:9:from .config import DEFAULT_TIMEOUT
src/client.py:57:    resp = session.get(url, timeout=DEFAULT_TIMEOUT)
tests/test_client.py:22:    assert client.fetch('http://x').status == 200"""


def render(msgs, tools=None, think=False):
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=think)


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


def build():
    m = RefModel()
    os.makedirs(G + "/texts", exist_ok=True)
    gen = torch.Generator().manual_seed(1234)
    out = {}
    t0 = time.time()
    # 1. GPQA-style with thinking
    p = enc(
        render(
            [
                {"role": "system", "content": "You are a careful scientific assistant."},
                {"role": "user", "content": GPQA},
            ],
            think=True,
        )
    )
    new, *_ = generate(m, p, 700, gen)
    out["gpqa"] = (p + new, [0] * len(p) + [1] * len(new))
    print("gpqa", len(p), len(new), time.time() - t0, flush=True)
    # 2. code / patch, thinking off
    p = enc(render([{"role": "user", "content": CODE}]))
    new, *_ = generate(m, p, 600, gen)
    out["code"] = (p + new, [0] * len(p) + [1] * len(new))
    print("code", len(p), len(new), time.time() - t0, flush=True)
    # 3. agentic: tool call -> tool output -> continuation
    msgs = [
        {
            "role": "system",
            "content": "You are a coding agent working in a Python repository. Use the tools to investigate before answering.",
        },
        {
            "role": "user",
            "content": "The HTTP client times out too early in production. Find where the default timeout is defined and tell me how to make it configurable via an environment variable.",
        },
    ]
    p = enc(render(msgs, tools=TOOLS))
    seg1, cache, pos = generate(m, p, 200, gen, stop_extra=(TOOL_END,))
    call_ids = list(seg1)
    # tool response text, as the template renders it; then the model continues
    tr = enc('<|tool_response>response:run_shell{value:<|"|>' + TOOL_OUT1 + '<|"|>}<tool_response|>')
    if call_ids and call_ids[-1] in STOP and call_ids[-1] != TOOL_END:
        call_ids = call_ids[:-1]
    # feed only the new tokens (cache holds p + seg1[:-1] ... simplest: rebuild cleanly)
    full_prefix = p + call_ids + tr
    seg2, *_ = generate(m, full_prefix, 450, gen)
    ids = full_prefix + seg2
    mask = [0] * len(p) + [1] * len(call_ids) + [2] * len(tr) + [1] * len(seg2)
    out["agentic"] = (ids, mask)
    print("agentic", len(p), len(call_ids), len(tr), len(seg2), time.time() - t0, flush=True)
    # 4. math reasoning with thinking
    p = enc(render([{"role": "user", "content": MATH}], think=True))
    new, *_ = generate(m, p, 800, gen)
    out["math"] = (p + new, [0] * len(p) + [1] * len(new))
    print("math", len(p), len(new), time.time() - t0, flush=True)
    for k, (ids, mask) in out.items():
        json.dump(
            {"name": k, "ids": ids, "role": mask, "text": tok.decode(ids)}, open(f"{G}/texts/{k}.json", "w"), indent=0
        )


def gold():
    m = RefModel()
    sel_q = [0, 5, 6, 23, 47]
    for fn in sorted(os.listdir(G + "/texts")):
        name = fn[:-5]
        d = json.load(open(f"{G}/texts/{fn}"))
        ids = torch.tensor(d["ids"])
        S = len(ids)
        T = {"ids": ids.to(torch.int64)}
        with torch.no_grad():
            h = m.embed(ids)
            T["embed"] = h.clone()
            cache = m.new_cache()
            for i in range(m.n_layers):
                T[f"layer{i}.in"] = h.clone()
                h, q = m.layer(i, h, cache, 0, return_qkv=True)
                T[f"layer{i}.out"] = h.clone()
                T[f"layer{i}.k"] = cache["K"][i].contiguous()
                T[f"layer{i}.v"] = cache["V"][i].contiguous()
                if i in sel_q:
                    T[f"layer{i}.q"] = q.contiguous()
            T["logits"] = m.head(h).contiguous()
        save_file(T, f"{G}/{name}.safetensors")
        json.dump(
            {"name": name, "n_tokens": S, "role": d["role"], "embed_scale": "exact", "q_layers": sel_q},
            open(f"{G}/{name}.json", "w"),
        )
        print(name, S, flush=True)


if __name__ == "__main__":
    {"gen": build, "gold": gold}[sys.argv[1]]()
