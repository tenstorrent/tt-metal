# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Extend the 131072 reference (long_context.py) to N tokens (524288): only the new tokens are computed.

python extend_context.py 524288    resumable: run it again after an interruption
work/ref/long512k/
  prefix.json                ids[:131072] are those of long128k; kinds; pos: scored positions of the new part
  seg_S/kv_XX.safetensors    fp32 K, V of segment S (full layers: the segment's own entries; sliding: last 2047)
  seg_S/hidden_LL.pt         hidden states after LL layers, every 4 layers, removed when the segment is done
  seg_S/rows.safetensors     fp32 log-probs of the segment's scored positions, compare.py's format
  partial/                   everything scored so far as a complete compare.py set, rewritten after each segment
  texts.json, agent_N.safetensors, answer.txt    at the end, with the question and the model's answer
The first segment ends right after the scored turn at 262144.
"""

import argparse
import json
import random
import time

import model as ref
import torch
from gen_texts import EOT, MODEL, SITE, TOOL, USER
from long_context import FILES, QUESTION, WORK, generate, score_rows
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

BASE = 131072
INSERTS = {262144: ("reason_orbit_b", "reason_spin_b", "cal_code_b"), 393216: ("cal_reason", "cal_code")}
PACKAGES = "networkx sympy starlette httpx urllib3 click flask jinja2 packaging tqdm yaml".split()
SEGMENT = 131072


def more_files(used):
    out = []
    for p in PACKAGES:
        for f in sorted((SITE / p).rglob("*.py")):
            name = str(f.relative_to(SITE))
            if "test" not in name and name not in used and 500 <= len(f.read_text().splitlines()) <= 2500:
                out.append(name)
    random.Random(20261226).shuffle(out)
    return [f for f in FILES if f not in used] + [f for f in out if f not in FILES]


def build(n, tok):
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    base = json.loads((WORK / f"long{BASE // 1024}k/prefix.json").read_text())
    ids, kinds, pos, used = list(base["ids"]), list(base["kinds"]), [], list(base["files"])
    short = {t["name"]: t for t in json.loads((WORK / "texts_short.json").read_text())}
    tail = enc("<|start|>assistant to=user<|message|>I have read the files. What would you like to know?<|eot|>")
    close = enc("\n</tool_output><|eot|>")
    todo, cuts = [(t, x) for t, x in INSERTS.items() if t < 0.9 * n], []

    def add(t, kind):
        ids.extend(t)
        kinds.extend([kind] * len(t))

    add(enc("<|start|>user<|message|>There are more. Please go on reading the files.<|eot|>"), USER)
    for f in more_files(used):
        lines = (SITE / f).read_text().replace("<|", "< |").splitlines()[:1200]
        used.append(f)
        for a in range(0, len(lines), 150):
            b = min(a + 150, len(lines))
            call = (
                f'<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name="read_file">\n'
                f'<atem:parameter name="path">{f}</atem:parameter>\n<atem:parameter name="start">{a + 1}'
                f'</atem:parameter>\n<atem:parameter name="end">{b}</atem:parameter>\n'
                f"</atem:invoke>\n</atem:function_calls><|eot|>"
            )
            body = "\n".join(f"{a + 1 + i}\t{l}" for i, l in enumerate(lines[a:b]))
            add(enc(call), MODEL)
            out = enc(f'<|start|>tool read_file<|message|><tool_output name="read_file">\n{body}')
            room = n - len(ids) - len(close) - len(tail)
            if len(out) + 400 >= room:
                if len(out) < room:
                    out += enc("\n" + "\n".join(lines[:400]))
                add(out[:room] + close, TOOL)
                add(tail, MODEL)
                assert len(ids) == len(kinds) == n, (len(ids), n)
                ends = [BASE]
                for c in cuts + [n]:  # segments of at most SEGMENT tokens, one of them ending after each scored turn
                    k = -(-(c - ends[-1]) // (SEGMENT + 4096))
                    s = ends[-1]
                    ends += [s + (c - s) * (i + 1) // k for i in range(k)]
                return dict(ids=ids, kinds=kinds, files=list(dict.fromkeys(used)), pos=pos, ends=ends)
            add(out + close, TOOL)
            if todo and len(ids) >= todo[0][0]:
                add(enc("<|start|>assistant to=user<|message|>I have read this part.<|eot|>"), MODEL)
                for name in todo.pop(0)[1]:
                    t = short[name]
                    i = t["kinds"].index(USER)
                    start = len(ids)
                    ids += t["ids"][i:]
                    kinds += t["kinds"][i:]
                    pos += range(start, len(ids) - 1)
                    if ids[-1] != EOT:
                        add([EOT], MODEL)
                cuts.append(len(ids))
                add(enc("<|start|>user<|message|>Thanks. Please go on reading the files.<|eot|>"), USER)
    raise RuntimeError("not enough files")


def segment_kv(d, i, s):
    """(k, v, k0) of layer i seen by segment s: everything before it."""
    base = load_file(str(WORK / f"long{BASE // 1024}k/kv_{i:02d}.safetensors"))
    parts = [base] + [load_file(str(d / f"seg_{j}/kv_{i:02d}.safetensors")) for j in range(s)]
    if not ref.CFG.is_full(i):
        parts = parts[-1:]
    return torch.cat([p["k"] for p in parts], 1), torch.cat([p["v"] for p in parts], 1), int(parts[0]["k0"])


@torch.no_grad()
def run_segment(d, pre, s, W):
    e = d / f"seg_{s}"
    e.mkdir(exist_ok=True)
    a, b = pre["ends"][s], pre["ends"][s + 1]
    ck = sorted(e.glob("hidden_*.pt"))
    first = int(ck[-1].stem.split("_")[1]) if ck else 0
    x = torch.load(ck[-1]) if ck else W.embed(torch.tensor(pre["ids"][a:b]))
    print(f"segment {s}: positions {a}..{b - 1}, from layer {first}", flush=True)
    for i in range(first, ref.CFG.n_layers):
        t = time.time()
        x, (k, v, k0) = ref.decoder_layer(x, W.layer(i), i, q0=a, past=segment_kv(d, i, s))
        if ref.CFG.is_full(i):
            k, v, k0 = k[:, -(b - a) :], v[:, -(b - a) :], a
        kv = dict(k=k.contiguous().clone(), v=v.contiguous().clone(), k0=torch.tensor(k0))
        save_file(kv, str(e / f"kv_{i:02d}.safetensors"))
        if i % 4 == 3 and i + 1 < ref.CFG.n_layers:
            f = e / f"hidden_{i + 1:02d}.pt"
            torch.save(x, str(f) + ".tmp")
            (e / (f.name + ".tmp")).rename(f)
            for c in ck:
                c.unlink()
            ck = [f]
        print(f"segment {s} layer {i}: {time.time() - t:.0f} s", flush=True)
    rows = [p - a for p in pre["pos"] if a <= p < b]
    if rows:
        save_file(score_rows(x, rows, W, q0=a), str(e / "rows.safetensors"))
    (e / "done").touch()
    for c in ck:
        c.unlink()


def collect(d, s, extra=None):
    """All scored rows up to segment s (and the answer's), positions ascending."""
    files = [WORK / f"long{BASE // 1024}k/prefix_rows.safetensors"] + [
        d / f"seg_{j}/rows.safetensors" for j in range(s + 1)
    ]
    parts = [load_file(str(f)) for f in files if f.exists()] + ([extra] if extra else [])
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    p.add_argument("--new", type=int, default=640)
    p.add_argument("--build-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    d, name = WORK / f"long{a.n // 1024}k", f"agent_{a.n}"
    d.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    W = ref.Weights()
    if not (d / "prefix.json").exists():
        (d / "prefix.json").write_text(json.dumps(build(a.n, tok)))
    pre = json.loads((d / "prefix.json").read_text())
    print(a.n, "tokens,", len(pre["files"]), "files, segment ends", pre["ends"], "scored", len(pre["pos"]), flush=True)
    if a.build_only:
        return
    n_seg = len(pre["ends"]) - 1
    for s in range(n_seg):
        if not (d / f"seg_{s}/done").exists():
            run_segment(d, pre, s, W)
            part = d / "partial"
            part.mkdir(exist_ok=True)
            end = pre["ends"][s + 1]
            t = dict(name=name, kind="agentic", prefix=end, ids=pre["ids"][:end], kinds=pre["kinds"][:end])
            (part / "texts.json").write_text(json.dumps([t]))
            save_file(collect(d, s), str(part / f"{name}.safetensors"))
            print(f"partial results up to {end} written", flush=True)
    kv = [segment_kv(d, i, n_seg) for i in range(ref.CFG.n_layers)]
    if not (d / "texts.json").exists():
        f = pre["files"]
        q = QUESTION.format(first=f[0], mid=f[len(f) // 2], last=f[-1])
        q = tok(f"<|start|>user<|message|>{q}<|eot|><|start|>assistant", add_special_tokens=False).input_ids
        new = generate(q, a.n, list(kv), a.new)
        kinds = pre["kinds"] + [USER] * (len(q) - 2) + [MODEL] * (len(new) + 2)
        t = dict(name=name, kind="agentic", prefix=a.n, ids=pre["ids"] + q + new, kinds=kinds)
        (d / "texts.json").write_text(json.dumps([t]))
        (d / "answer.txt").write_text(tok.decode(q + new))
    ids = json.loads((d / "texts.json").read_text())[0]["ids"]
    x = W.embed(torch.tensor(ids[a.n :]))
    for i in range(ref.CFG.n_layers):
        x, _ = ref.decoder_layer(x, W.layer(i), i, q0=a.n, past=kv[i])
    out = collect(d, n_seg - 1, score_rows(x, range(len(ids) - 1 - a.n), W, q0=a.n))
    save_file(out, str(d / f"{name}.safetensors"))
    print(len(out["pos"]), "scored positions; done", flush=True)


if __name__ == "__main__":
    main()
