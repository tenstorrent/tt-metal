# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Long-context reference: an agentic prefix of exactly N tokens, then a question about it and the model's answer.

python long_context.py N    (32768, 131072, ...) runs what is missing of
 1. build    work/ref/longNk/prefix.json   chat with real source files as tool outputs, exactly N tokens
 2. prefix   work/ref/longNk/kv_XX.safetensors   fp32 K, V per layer after the prefix (sliding layers: last 2047);
             resumes from the last checkpoint of the hidden states
 3. generate the question and the model's own answer (bf16 matmuls, the card's sampling) from that cache
 4. score    fp32 log-probs of all positions of question and answer: compare.py's format, positions absolute
"""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import model as ref
import torch
from compare import BUCKETS
from gen_texts import EOS, EOT, MODEL, SITE, SYS, TOOL, TOOLS, USER, sample
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref")
FILES = [
    "starlette/responses.py",
    "requests/models.py",
    "sympy/ntheory/factor_.py",
    "networkx/algorithms/dag.py",
    "urllib3/connectionpool.py",
    "networkx/algorithms/flow/maxflow.py",
    "jinja2/lexer.py",
    "click/core.py",
    "sympy/solvers/diophantine/diophantine.py",
    "networkx/classes/graph.py",
    "flask/app.py",
    "httpx/_client.py",
    "sympy/matrices/dense.py",
    "jinja2/compiler.py",
    "sympy/core/expr.py",
    "networkx/drawing/layout.py",
    "sympy/polys/densetools.py",
    "urllib3/response.py",
    "sympy/series/limits.py",
]
# At about these positions the user asks something else and the model's own (short set) answer follows: scored buckets
# inside the prefix.
INSERTS = {
    8000: ("reason_nmr", "code_lru"),
    16000: ("reason_genetics", "code_cpp"),
    32000: ("reason_orbit", "code_lru_b"),
    64000: ("reason_spin", "reason_nmr_b"),
    100000: ("reason_genetics_b", "code_cpp_b"),
    160000: ("reason_orbit_b", "reason_spin_b"),
}
QUESTION = (
    "Answer from what you have read, without calling tools again. 1. Quote the signature of the first public function "
    "defined in {first} and say what it returns. 2. In {mid}, name the exception classes that are raised and in which "
    "functions. 3. Write one new helper function in the style of {last} with a docstring and an example, and explain "
    "how it uses the functions that are already there."
)


def build(n, tok):
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    kw = dict(tokenize=False, current_date="2026-12-25", reasoning_effort="low", tools=TOOLS)
    task = "The repository root holds several Python packages. Read the files I name, then I will ask questions about them."
    head, rest = tok.apply_chat_template([{"role": "user", "content": task}], **kw).split("<|start|>user", 1)
    ids, kinds = enc(head), []
    kinds += [SYS] * len(ids)
    tail = enc("<|start|>assistant to=user<|message|>I have read the files. What would you like to know?<|eot|>")
    close = enc("\n</tool_output><|eot|>")

    def add(t, kind):
        ids.extend(t)
        kinds.extend([kind] * len(t))

    add(enc("<|start|>user" + rest), USER)
    used, pos = [], []
    short = {t["name"]: t for t in json.loads((WORK / "texts_short.json").read_text())}
    todo = [(t, names) for t, names in INSERTS.items() if t < 0.8 * n]
    for f in FILES * 4:
        lines = (SITE / f).read_text().replace("<|", "< |").splitlines()[:1200]
        used.append(f)
        for a in range(0, len(lines), 150):
            call = (
                f'<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name="read_file">\n'
                f'<atem:parameter name="path">{f}</atem:parameter>\n<atem:parameter name="start">{a + 1}'
                f'</atem:parameter>\n<atem:parameter name="end">{min(a + 150, len(lines))}</atem:parameter>\n'
                f"</atem:invoke>\n</atem:function_calls><|eot|>"
            )
            body = "\n".join(f"{a + 1 + i}\t{l}" for i, l in enumerate(lines[a : a + 150]))
            add(enc(call), MODEL)
            out = enc(f'<|start|>tool read_file<|message|><tool_output name="read_file">\n{body}')
            room = n - len(ids) - len(close) - len(tail)
            if len(out) + 400 >= room:  # the last output is cut so that the prefix has exactly n tokens
                if len(out) < room:
                    out += enc("\n" + "\n".join(l for l in lines[:400]))
                add(out[:room], TOOL)
                add(close, TOOL)
                add(tail, MODEL)
                assert len(ids) == len(kinds) == n, (len(ids), n)
                files = list(dict.fromkeys(used))
                return dict(ids=ids, kinds=kinds, files=files, pos=pos)
            add(out + close, TOOL)
            if todo and len(ids) >= todo[0][0]:
                add(enc("<|start|>assistant to=user<|message|>I have read this part.<|eot|>"), MODEL)
                for name in todo.pop(0)[1]:
                    t = short[name]
                    b = t["kinds"].index(USER)
                    start = len(ids)
                    ids += t["ids"][b:]
                    kinds += t["kinds"][b:]
                    pos += range(start, len(ids) - 1)  # user question and model-written answer
                    if ids[-1] != EOT:
                        add([EOT], MODEL)
                add(enc("<|start|>user<|message|>Thanks. Please go on reading the files.<|eot|>"), USER)


def checkpoint(x, f, old):
    """Hidden states after a layer, written aside and renamed, then the older ones removed."""
    tmp = Path(str(f) + ".tmp")
    torch.save(x, tmp)
    tmp.rename(f)
    for c in old:
        c.unlink()
    return [f]


@torch.no_grad()
def run_prefix(ids, pos, W, d):
    ck = sorted(d.glob("hidden_*.pt"))
    first = int(ck[-1].stem.split("_")[1]) if ck else 0
    x = torch.load(ck[-1]) if ck else W.embed(torch.tensor(ids))
    for i in range(first, ref.CFG.n_layers):
        t = time.time()
        x, (k, v, k0) = ref.decoder_layer(x, W.layer(i), i)
        save_file(
            dict(k=k.contiguous().clone(), v=v.contiguous().clone(), k0=torch.tensor(k0)),
            str(d / f"kv_{i:02d}.safetensors"),
        )
        print(f"layer {i}: {time.time() - t:.0f} s", flush=True)
        if i + 1 < ref.CFG.n_layers:
            ck = checkpoint(x, d / f"hidden_{i + 1:02d}.pt", ck)
    save_file(score_rows(x, sorted(pos), W), str(d / "prefix_rows.safetensors"))
    for c in ck:
        c.unlink()


def score_rows(x, rows, W, q0=0):
    """Log-probs after rows (indices into x) in compare.py's format."""
    nw, head, lps, lses = W.final_norm(), W.lm_head(), [], []
    rows = torch.tensor(rows, dtype=torch.long)
    for c in rows.split(512):
        l = ref.softcap(ref.raw_logits(x[c], nw, head))
        lses.append(l.logsumexp(-1))
        lps.append((l - lses[-1][:, None]).half())
    return dict(pos=(rows + q0).int(), logprobs=torch.cat(lps), lse=torch.cat(lses))


def load_kv(d):
    out = []
    for i in range(ref.CFG.n_layers):
        c = load_file(str(d / f"kv_{i:02d}.safetensors"))
        out.append((c["k"], c["v"], int(c["k0"])))
    return out


@torch.no_grad()
def generate(prompt, n, kv, count, seed=1):
    m = ref.Model(dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(seed)
    l, c = m.prefill(prompt, dict(pos=n, kv=kv))
    out = [sample(l[-1], g)]
    b = m.join([c], count)
    while len(out) < count and out[-1] not in (EOT, EOS):
        out.append(sample(m.step([out[-1]], b)[0], g))
    return out


@torch.no_grad()
def score(ids, n, kv, W, d, f):
    x = W.embed(torch.tensor(ids[n:]))
    for i in range(ref.CFG.n_layers):
        x, _ = ref.decoder_layer(x, W.layer(i), i, q0=n, past=kv[i])
    new = score_rows(x, range(len(ids) - 1 - n), W, q0=n)
    old = load_file(str(d / "prefix_rows.safetensors"))
    out = {k: torch.cat([old[k], new[k]]) for k in new}
    save_file(out, str(f))
    nll = -out["logprobs"].gather(1, torch.tensor(ids)[out["pos"].long() + 1][:, None])[:, 0].float()
    for lo, hi in BUCKETS:
        m = (out["pos"] >= lo) & (out["pos"] < hi)
        if m.any():
            print(
                f"positions {out['pos'][m].min()}..{out['pos'][m].max()}: {int(m.sum())} scored, NLL {nll[m].mean():.3f}"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    p.add_argument("--new", type=int, default=640)
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    d = WORK / f"long{a.n // 1024}k"
    d.mkdir(parents=True, exist_ok=True)
    (d / "PID").write_text(f"{os.getpid()}\n")  # to pause: kill -STOP / -CONT
    tok = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    W = ref.Weights()
    if not (d / "prefix.json").exists():
        (d / "prefix.json").write_text(json.dumps(build(a.n, tok)))
    pre = json.loads((d / "prefix.json").read_text())
    print(a.n, "tokens from", pre["files"], flush=True)
    if not (d / "kv_51.safetensors").exists():
        t = time.time()
        run_prefix(pre["ids"], pre["pos"], W, d)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"prefix: {time.time() - t:.0f} s, peak RSS {rss:.0f} GB (mapped weight files included)", flush=True)
    kv, name = load_kv(d), f"agent_{a.n}"
    if not (d / "texts.json").exists():
        f = pre["files"]
        q = QUESTION.format(first=f[0], mid=f[len(f) // 2], last=f[-1])
        q = tok(f"<|start|>user<|message|>{q}<|eot|><|start|>assistant", add_special_tokens=False).input_ids
        new = generate(q, a.n, list(kv), a.new)
        t = dict(
            name=name,
            kind="agentic",
            prefix=a.n,
            ids=pre["ids"] + q + new,
            kinds=pre["kinds"] + [USER] * (len(q) - 2) + [MODEL] * (len(new) + 2),
        )
        (d / "texts.json").write_text(json.dumps([t]))
        (d / "answer.txt").write_text(tok.decode(q + new))
    t = json.loads((d / "texts.json").read_text())[0]
    score(t["ids"], a.n, kv, W, d, d / f"{name}.safetensors")


if __name__ == "__main__":
    main()
