# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PCC gate for GLM-5.3's DFlash 2 tap export (CPU, after a run of tap_reader.py --dump-dir).

The golden (glm53-dflash2 traces) holds ``reduced_hidden = fc(cat(taps at target_layer_ids))`` in fp32 for every
position of each request, with incoai's GLM-5.3-DFlash2 ``fc.weight``. This applies the same fc in fp32 to the
exported raw bf16 taps and reports the PCC per request and per position range.

Tap convention: with ``--shifts -1,0,1`` and the run exporting layers L-1, L, L+1 for each target, the fc is applied
to each shifted set; the best shift says which layer's output the golden's layer id names (shift 0: layer L's final
residual output, i.e. layer L+1's input). ``--row-offsets`` also compares device row i with golden row i+o.

    python models/demos/deepseek_v3_d_p/tests/dflash_prefill/glm53_tap_pcc_gate.py --dump-dir D --prompts P/slots.json
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import torch
from safetensors import safe_open

GOLDEN = "/mnt/weka/model-cache/scratch/dflash-training/traces/glm53-dflash2"
RANGES = ((0, 1), (1, 128), (128, 512), (512, 2048), (2048, 5120), (5120, 1 << 30))


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def row_pcc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.double(), b.double()
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-30)


def load_slot(dump_dir: str, slot: int) -> torch.Tensor:
    """[n_exported_layers, L, hidden] fp32 from the slot's chunk files, in position order."""
    parts = []
    for f in glob.glob(os.path.join(dump_dir, f"s{slot}_*_*.npy")):
        m = re.match(rf"s{slot}_(\d+)_(\d+)\.npy", os.path.basename(f))
        parts.append((int(m.group(1)), int(m.group(2)), f))
    parts.sort()
    assert parts, f"no dumped chunks for slot {slot} in {dump_dir}"
    pos = 0
    arrs = []
    for s, e, f in parts:
        assert s == pos, f"slot {slot}: chunk starts at {s}, expected {pos} (missing chunk?)"
        arrs.append(np.load(f))
        pos = e
    u16 = np.concatenate(arrs, axis=1)
    return torch.from_numpy(u16.astype(np.int32) << 16).view(torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--prompts", required=True, help="slots.json: {slot: request name}")
    ap.add_argument("--golden", default=GOLDEN)
    ap.add_argument("--shifts", default="0")
    ap.add_argument("--row-offsets", default="0")
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    exported = json.load(open(os.path.join(a.dump_dir, "layers.json")))["layers"]
    slots = {int(k): v for k, v in json.load(open(a.prompts)).items()}
    with safe_open(os.path.join(a.golden, "drafter-incoai-GLM-5.3-DFlash2", "model.safetensors"), "pt") as f:
        w = f.get_tensor("fc.weight").float()  # [hidden, n_targets * hidden]
    cfg = json.load(open(os.path.join(a.golden, "drafter-incoai-GLM-5.3-DFlash2", "config.json")))
    targets = cfg["dflash_config"]["target_layer_ids"]
    shifts = [int(x) for x in a.shifts.split(",")]
    offsets = [int(x) for x in a.row_offsets.split(",")]
    print(f"[gate] exported layers {exported}; drafter targets {targets}; fc {tuple(w.shape)} fp32")

    results = {}
    worst = float("inf")
    evaluated = 0
    for slot, name in sorted(slots.items()):
        g = torch.load(os.path.join(a.golden, "traces", f"{name}.pt"), map_location="cpu", weights_only=False)
        gold = g["reduced_hidden"].float()
        assert list(g["target_layer_ids"]) == targets
        taps = load_slot(a.dump_dir, slot)
        n = min(taps.shape[1], gold.shape[0])
        assert taps.shape[1] == gold.shape[0], f"{name}: {taps.shape[1]} device rows vs {gold.shape[0]} golden"
        res = {"rows": n}
        for sh in shifts:
            idx = [exported.index(t + sh) for t in targets if t + sh in exported]
            if len(idx) != len(targets):
                continue
            feats = taps[idx].permute(1, 0, 2).reshape(n, -1)  # [L, n_targets * hidden] in target order
            red = feats @ w.T
            for off in offsets:
                if off >= 0:
                    d, gg = red[: n - off], gold[off:n]
                else:
                    d, gg = red[-off:n], gold[: n + off]
                key = f"shift{sh:+d}_off{off:+d}"
                r = {"pcc": pcc(d, gg), "pcc_excl_pos0": pcc(d[1:], gg[1:]) if off == 0 else None}
                rp = row_pcc(d, gg)
                r["row_pcc_mean"] = float(rp.mean())
                r["row_pcc_min"] = float(rp.min())
                ranges = {}
                for lo, hi in RANGES:
                    if off == 0 and lo < n:
                        ranges[f"{lo}-{min(hi, n)}"] = pcc(d[lo:hi], gg[lo:hi])
                r["ranges"] = ranges
                res[key] = r
                if sh == 0 and off == 0:
                    if not np.isfinite(r["pcc"]):
                        raise SystemExit(f"[gate] FAIL: non-finite PCC ({r['pcc']}) for slot {slot} {name}")
                    worst = min(worst, r["pcc"])
                    evaluated += 1
            del red, feats
        results[name] = res
        line = " ".join(
            f"{k}: pcc={v['pcc']:.5f} rowmean={v['row_pcc_mean']:.5f}" for k, v in res.items() if isinstance(v, dict)
        )
        print(f"[gate] slot {slot} {name} ({n} rows): {line}", flush=True)
        base = res.get("shift+0_off+0")
        if base:
            print(f"[gate]   ranges: " + ", ".join(f"[{k}] {v:.5f}" for k, v in base["ranges"].items()), flush=True)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
    if evaluated != len(slots):
        raise SystemExit(
            f"[gate] FAIL: evaluated shift 0 / offset 0 for only {evaluated}/{len(slots)} prompt slots "
            f"(exported layers {exported} missing targets {targets})"
        )
    print(f"[gate] min PCC (shift 0, offset 0) over requests: {worst:.5f}")
    if a.threshold and (not np.isfinite(worst) or worst < a.threshold):
        raise SystemExit(f"[gate] FAIL: min PCC {worst:.5f} < {a.threshold}")


if __name__ == "__main__":
    main()
