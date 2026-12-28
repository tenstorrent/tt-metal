# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tables from profile_prefill_layers.py: time by layer type, by chunk, and by op.

    python models/experimental/glm53/tests/prefill/summarize_prefill_profile.py /some/dir

Times are per chip, averaged over the chips. "slowest" is the mean, over layers, of the slowest chip's time; an op
with a large gap between the two is unevenly loaded. Collectives include waiting for the other chips to arrive.
"""

import sys
from collections import defaultdict
from pathlib import Path

import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config

MARKER = "accumulation"
KINDS = ("dense + indexer", "MoE + indexer", "MoE, reused indices")


def op_name(sources):
    ops = {s.split("/device/")[0].split("operations/")[-1] for s in sources if "operations/" in s}
    ops = sorted(o for o in ops if not o.startswith("tt_metal"))
    name = "+".join(o.split("/")[-1] for o in ops) or "?"
    return name


def layer_kind(layer):
    if layer < GLM53Config.NUM_DENSE_LAYERS:
        return KINDS[0]
    return KINDS[1] if GLM53Config.indexer_types()[layer] == "full" else KINDS[2]


def load(directory):
    """rows[(layer, chunk, half)] = {chip: [(op, start us, end us)], ...}, ends[(layer, chunk, half)][chip] = us"""
    rows, ends, meta = defaultdict(dict), defaultdict(dict), []
    for path in sorted(Path(directory).glob("profile_*.pt")):
        data = torch.load(path)
        meta.append({k: data[k] for k in ("first", "layers", "plain_ms", "profiled_ms", "dropped", "python_calls")})
        for c, chunk in enumerate(data["chunks"]):
            names = {k: op_name(v) for k, v in chunk["names"].items()}
            r = chunk["records"]
            for chip in r[:, 0].unique().tolist():
                x = r[r[:, 0] == chip]
                x = x[x[:, 2].argsort()]
                t0, us = x[0, 2], x[0, 4].item() * 1e3
                half = -1
                for _, rid, start, end, _ in x.tolist():
                    start, end, op = (start - t0.item()) / us, (end - t0.item()) / us, names[int(rid)]
                    if op == MARKER:
                        if half >= 0:
                            ends[key][chip] = start
                        half += 1
                        key = (data["first"] + half // 2, c, half % 2)
                        rows[key][chip] = [("marker", start, end)]
                    elif half >= 0:
                        rows[key][chip].append((op, start, end))
                assert half + 1 == 2 * data["layers"], (half, data["layers"])
                ends[key][chip] = end
    return rows, ends, meta


def main():
    rows, ends, meta = load(sys.argv[1])
    show = [int(c) for c in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 11]
    chunks = max(k[1] for k in rows) + 1
    firsts = {m["first"] for m in meta}  # their first ops wait on the host
    mean = lambda v: sum(v) / len(v)
    span = {k: mean([ends[k][chip] - ops[0][1] for chip, ops in v.items()]) / 1e3 for k, v in rows.items()}
    layers = sorted({k[0] for k in rows})
    for m in meta:
        print(
            f"layers {m['first']}+{m['layers']}: {sum(m['plain_ms']):.0f} ms plain, {sum(m['profiled_ms']):.0f} profiled"
        )
    print("\nms per layer: attention / FFN / total, by chunk")
    for kind in KINDS:
        ls = [l for l in layers if layer_kind(l) == kind and l not in firsts]
        print(f"{kind} ({len([l for l in layers if layer_kind(l) == kind])} layers)")
        for half, name in ((0, "attention"), (1, "FFN")):
            print(f"  {name:10}" + " ".join(f"{mean([span[l, c, half] for l in ls]):6.2f}" for c in range(chunks)))
        print(
            "  total     "
            + " ".join(f"{mean([span[l, c, 0] + span[l, c, 1] for l in ls]):6.2f}" for c in range(chunks))
        )
        total = sum(span[l, c, h] for l in layers if layer_kind(l) == kind for c in range(chunks) for h in (0, 1))
        print(f"  all chunks and layers: {total:.0f} ms")
    print("\nper layer, total ms at chunks", show)
    for l in layers:
        print(f"  {l:2} {layer_kind(l):20}" + "  ".join(f"{span[l, c, 0]:6.2f} + {span[l, c, 1]:6.2f}" for c in show))
    for kind in KINDS:
        ls = [l for l in layers if layer_kind(l) == kind and l not in firsts]
        for half in (0, 1):
            print(f"\n{kind}, {'FFN' if half else 'attention'}: us at chunks {show} as mean / slowest chip")
            table = []
            for c in show:
                acc = defaultdict(lambda: [0.0, 0.0])
                gap = 0.0
                for l in ls:
                    per = defaultdict(list)
                    for chip, ops in rows[l, c, half].items():
                        last = None
                        for i, (op, start, end) in enumerate(ops):
                            per[i, op].append(end - start)
                            gap += max(0.0, start - last) if last is not None else 0.0
                            last = end if last is None else max(last, end)
                    for k, v in per.items():
                        acc[k][0] += mean(v) / len(ls)
                        acc[k][1] += max(v) / len(ls)
                acc[999, "(gaps)"] = [gap / len(ls) / len(rows[ls[0], c, half])] * 2
                table.append(acc)
            for k in sorted({k for t in table for k in t}):
                print(f"  {k[0]:3} {k[1][:58]:58}" + "  ".join(f"{t[k][0]:8.0f} /{t[k][1]:7.0f}" for t in table))


if __name__ == "__main__":
    main()
