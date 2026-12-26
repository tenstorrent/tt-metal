# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Generate the short teacher-forcing texts with the model itself (bf16 matmuls on CPU, the card's sampling).

Reasoning, code and agentic chats in the model's own format. The agentic ones run a real tool loop: the tools below are
read-only Python functions limited to one package directory; nothing the model writes is executed.
Output: texts_short.json: [{name, kind, split, ids, kinds}], kinds per token: 0 system, 1 user, 2 model-written, 3 tool output.
"""

import argparse
import json
import re
import time
from pathlib import Path

import jinja2
import model as ref
import torch
from transformers import AutoTokenizer

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref")
SITE = Path(jinja2.__file__).parent.parent
EOT, EOM, EOS = 200008, 200007, 200001
SYS, USER, MODEL, TOOL = 0, 1, 2, 3


def fn(name, desc, **props):
    p = {k: {"type": t, "description": d} for k, (t, d) in props.items()}
    params = {"type": "object", "properties": p, "required": [next(iter(p))]}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOLS = [
    fn("list_dir", "List a directory of the repository.", path=("string", "Path relative to the repository root")),
    fn(
        "read_file",
        "Read lines of a file, with line numbers.",
        path=("string", "Path relative to the repository root"),
        start=("integer", "First line, from 1"),
        end=("integer", "Last line"),
    ),
    fn(
        "grep",
        "Search files of the repository with a regular expression.",
        pattern=("string", "Python regular expression"),
        path=("string", "File or directory, default the root"),
    ),
]


def run_tool(root, name, args, limit=2600):
    """Read-only, confined to root."""
    try:
        path = (root / args.get("path", ".").lstrip("/")).resolve()
        if not path.is_relative_to(root.resolve()) or not path.exists():
            return f"error: no such path: {args.get('path')}"
        if name == "list_dir":
            out = "\n".join(sorted(p.name + "/" * p.is_dir() for p in path.iterdir() if p.name != "__pycache__"))
        elif name == "read_file":
            lines = path.read_text().splitlines()
            a = max(1, int(args.get("start", 1)))
            b = min(len(lines), int(args.get("end", a + 79)), a + 119)
            out = "\n".join(f"{i}\t{lines[i - 1]}" for i in range(a, b + 1))
        elif name == "grep":
            if len(args["pattern"]) > 80:
                return "error: pattern too long"
            rx, hits = re.compile(args["pattern"]), []
            for f in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
                hits += [
                    f"{f.relative_to(root)}:{n}:{l}"
                    for n, l in enumerate(f.read_text().splitlines(), 1)
                    if rx.search(l)
                ]
            out = "\n".join(hits[:40]) or "no matches"
        else:
            return f"error: unknown tool {name}"
    except Exception as e:  # shown to the model, as a harness would
        return f"error: {type(e).__name__}: {e}"
    return out if len(out) <= limit else out[:limit] + "\n... [truncated]"


# (name, kind, split, reasoning effort, max generated tokens, package or None, user text)
CHATS = [
    (
        "reason_nmr",
        "reasoning",
        "score",
        "xhigh",
        450,
        None,
        "A compound C9H10O2 shows IR absorption at 1720 cm^-1 and 1H NMR signals at 1.39 (t, 3H), 4.37 (q, 2H), 7.43 (t, 2H), "
        "7.54 (t, 1H) and 8.05 (d, 2H) ppm. It is treated with excess phenylmagnesium bromide, then aqueous acid. What is the "
        "product, and how many signals does its 13C NMR spectrum have?\n(A) 4 (B) 5 (C) 7 (D) 9\nEnd with 'Answer: X'.",
    ),
    (
        "reason_spin",
        "reasoning",
        "score",
        "xhigh",
        450,
        None,
        "Two spin-1/2 particles interact through H = J S1.S2 + b (S1z - S2z). At t = 0 the state is |up, down>. Derive the "
        "probability that at time t the state is |down, up>, and give its maximum for b = J (hbar = 1).",
    ),
    (
        "reason_genetics",
        "reasoning",
        "score",
        "xhigh",
        450,
        None,
        "In a fly species, genes a, b and c are linked. A triple heterozygote is testcrossed; the progeny are: + + + 38, a b c 42, "
        "a + + 402, + b c 398, a b + 6, + + c 4, a + c 52, + b + 58. Find the gene order, the map distances and the interference.",
    ),
    (
        "reason_orbit",
        "reasoning",
        "score",
        "xhigh",
        450,
        None,
        "A planet transits a 0.8 solar-mass, 0.75 solar-radius star every 12.4 days with depth 0.9% and impact parameter 0.3. "
        "Estimate the planet's radius in Earth radii, the semi-major axis, the transit duration and the equilibrium temperature "
        "for a stellar effective temperature of 5100 K and zero albedo.",
    ),
    (
        "code_lru",
        "code",
        "score",
        "low",
        450,
        None,
        "Write a thread-safe Python LRU cache with per-entry time to live, a maximum total size in bytes, and hit/miss "
        "statistics. Use only the standard library, add type hints, and include pytest tests for eviction and expiry.",
    ),
    (
        "code_cpp",
        "code",
        "score",
        "low",
        450,
        None,
        "Implement in C++20 a lock-free single-producer single-consumer ring buffer with batched push and pop. Explain the "
        "memory orders, then show a small benchmark main().",
    ),
    (
        "agent_jinja",
        "agentic",
        "score",
        "medium",
        560,
        "jinja2",
        "The repository root is the jinja2 package. A user reports that `{% include name ignore missing %}` still raises an error "
        "when `name` is a list with an undefined element. Find the code that handles this and explain what happens. Do not edit.",
    ),
    (
        "agent_requests",
        "agentic",
        "score",
        "medium",
        560,
        "requests",
        "The repository root is the requests package. We see the Authorization header disappear after a redirect to another port "
        "on the same host. Locate the logic, say if this is intended, and propose a minimal patch as a diff.",
    ),
    (
        "cal_reason",
        "reasoning",
        "calib",
        "xhigh",
        450,
        None,
        "Compute the pH of a solution made by mixing 50 mL of 0.20 M NH3 (Kb = 1.8e-5) with 30 mL of 0.20 M HCl, then the pH "
        "after adding 5 mL of 0.10 M NaOH. Then explain which species buffers the solution and derive the buffer capacity.",
    ),
    (
        "cal_code",
        "code",
        "calib",
        "low",
        450,
        None,
        "Write a Rust command line tool that counts words in files in parallel using only std, with a clean error type and tests.",
    ),
    (
        "cal_agent",
        "agentic",
        "calib",
        "medium",
        560,
        "urllib3",
        "The repository root is the urllib3 package. Explain how Retry decides whether a request with a Retry-After header is "
        "retried, with file and line references.",
    ),
]


class Stream:
    def __init__(self, tok, spec):
        self.name, self.kind, self.split, effort, self.budget, pkg, user = spec
        self.root, self.tok, self.written = SITE / pkg if pkg else None, tok, 0
        kw = dict(tokenize=False, current_date="2026-12-25", reasoning_effort=effort, tools=TOOLS if pkg else None)
        text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, **kw)
        head, rest = text.split("<|start|>user<|message|>", 1)
        self.ids, self.kinds = [], []
        self.add(self.enc(head), SYS)
        self.add(self.enc("<|start|>user<|message|>" + rest), USER)
        self.turn = len(self.ids)
        self.pending = list(self.ids)  # not yet in the KV cache
        self.cache, self.done = None, False

    def enc(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def add(self, ids, kind):
        self.ids += ids
        self.kinds += [kind] * len(ids)

    def push(self, t):
        self.add([t], MODEL)
        self.pending = [t]
        self.written += 1
        if self.written >= self.budget or t == EOS:
            self.done = True
        elif t == EOT:
            self.end_turn()

    def end_turn(self):
        text = self.tok.decode(self.ids[self.turn :])
        calls = re.findall(r'<atem:invoke name="([^"]+)">(.*?)</atem:invoke>', text, re.S)
        if self.root is None or not calls:
            self.done = True
            return
        out = ""
        for name, body in calls:
            args = dict(re.findall(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', body, re.S))
            res = run_tool(self.root, name, args).replace("<|", "< |")
            out += f'<|start|>tool {name}<|message|><tool_output name="{name}">\n{res}\n</tool_output><|eot|>'
        out = self.enc(out)
        self.add(out, TOOL)
        gen = self.enc("<|start|>assistant")
        self.add(gen, MODEL)
        self.pending += out + gen
        self.turn = len(self.ids)


def sample(logits, g, top_k=64, top_p=0.95):
    v, i = logits.topk(top_k)
    p = v.softmax(-1)
    p = p * ((p.cumsum(-1) - p) < top_p)
    return int(i[torch.multinomial(p, 1, generator=g)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(WORK / "texts_short.json"))
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    tok = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    g = torch.Generator().manual_seed(20261225)
    m = ref.Model(dtype=torch.bfloat16)
    streams = []
    old = {t["name"]: t for t in json.loads(Path(a.out).read_text())} if a.resume else {}
    for c in CHATS:
        if old:  # continue the texts of an interrupted run
            for name in (c[0], c[0] + "_b") if c[5] is None else (c[0],):
                s = Stream(tok, (name,) + c[1:])
                s.ids, s.kinds = old[name]["ids"], old[name]["kinds"]
                s.pending, s.written = list(s.ids), sum(k == MODEL for k in s.kinds)
                s.turn = max(i for i, k in enumerate(s.kinds) if k != MODEL) + 1
                s.done = s.written >= s.budget or s.ids[-1] in (EOS, EOT)
                streams.append(s)
            continue
        s = Stream(tok, c)
        streams.append(s)
        if c[5] is None:  # two samples of each chat without tools
            l, s.cache = m.prefill(s.pending, s.cache)
            z = Stream(tok, (c[0] + "_b",) + c[1:])
            z.cache = dict(pos=s.cache["pos"], kv=list(s.cache["kv"]))
            streams.append(z)
            for y in (s, z):
                y.push(sample(l[-1], g))
    t0, n = time.time(), 0
    batch = None
    while live := [s for s in streams if not s.done]:
        if batch is None or any(len(s.pending) > 1 for s in live):  # prompts and tool outputs: outside the batch
            for r, s in enumerate(members if batch else ()):
                s.cache = m.leave(batch, r)
            for s in live:
                while len(s.pending) > 1 and not s.done:
                    l, s.cache = m.prefill(s.pending, s.cache)
                    s.push(sample(l[-1], g))
            members = [s for s in live if not s.done]
            if not members:
                break
            batch = m.join([s.cache for s in members], max(s.budget - s.written for s in members) + 1)
        rows = [r for r, s in enumerate(members) if not s.done]
        l = m.step([members[r].pending[0] for r in rows], batch, rows)
        for r, row in zip(rows, l):
            members[r].push(sample(row, g))
        n += 1
        if n % 50 == 0:
            tot = sum(s.written for s in streams)
            print(f"{n} steps, {tot} tokens, {tot / (time.time() - t0):.1f} tok/s", flush=True)
            dump(streams, a.out)
    dump(streams, a.out)
    for s in streams:
        c = torch.bincount(torch.tensor(s.kinds), minlength=4).tolist()
        print(s.name, len(s.ids), "tokens; system, user, model, tool:", c)


def dump(streams, path):
    rows = [dict(name=s.name, kind=s.kind, split=s.split, ids=s.ids, kinds=s.kinds) for s in streams]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
