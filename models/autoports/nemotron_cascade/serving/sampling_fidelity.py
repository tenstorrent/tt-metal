# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only isolation of Cascade LM-head packing and full-vocab temperature 1, p=.95 sampling.

Run as a module with the local checkpoint and reference directories. For --agent-hidden
use the [53,1024,2688] stock FP32 HF residuals for reference/trajectory.py's 1024-token
input. Its output is recomputed in FP32 from the *same* hidden as each alternative.
The longer controls apply packing to gold logits independently of the projection.
The CPU projection models BF16 operands and block-float weights with FP32 accumulation.
It omits hardware-specific rounding inside the matmul and normalization.

KL measures raw full-softmax divergence before truncation. TV measures total variation
of the renormalized nucleus. "redraw" gives the probability that the selected token
would change using a *shared* random variate and walking IDs in ascending order.
It can greatly exceed TV. "q40" isolates only the sampler versus exact math on
identical BF16 logits. "packN" subtracts N before packing to BF16, which leaves
the normalizer invariant in exact arithmetic. "split_tie" counts positions where
the boundary divides a set of equal logits. "d_low" and "d_eos" are signed changes
in probability mass over IDs 0..2047 and ID 11 respectively.
"""

import argparse
import ctypes
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..reference.bfp import Checkpoint, quantizer, self_test

P = 0.95
Q = 1 << 32
P24 = round(P * (1 << 24))
SCALE = round(math.log2(math.e) * 65536)
LUT = np.rint(np.exp2(-np.arange(4096, dtype=np.float64) / 4096) * (1 << 31)).astype(np.int64)


def exponential():
    """Map every relevant Q16 difference to sample_math.hpp's integer mass."""
    z = np.arange((41 * Q - 1) // SCALE + 1, dtype=np.int64) * SCALE
    return np.append((LUT[(z >> 20) & 4095] << 9) >> (z >> 32), 0)


def nucleus(logits, table=None):
    # Stable sort in descending logit, ascending token ID. Never truncate the
    # tail until the mass of retained candidates provably covers the target.
    peak = logits.max()
    if table is None:
        weights = np.exp(logits.astype(np.float64) - peak)
        need = P * weights.sum()
    else:
        q16 = (logits * 65536).astype(np.int64)
        weights = table[np.minimum(q16.max() - q16, len(table) - 1)]
        need = (int(weights.sum()) * P24 + (1 << 24) - 1) >> 24
    for gap in (6, 10, 16, np.inf):
        ids = np.flatnonzero(logits >= peak - gap)
        if weights[ids].sum() >= need:
            break
    ids = ids[np.argsort(-logits[ids], kind="stable")]
    n = int(np.searchsorted(np.cumsum(weights[ids]), need)) + 1
    boundary = ids[n - 1]
    split = n < len(ids) and logits[ids[n]] == logits[boundary]
    ids = np.sort(ids[:n])
    cdf = weights[ids].cumsum()
    if table is not None:
        # Target=floor(total*u/2**32), u uniform across uint32.
        total = int(cdf[-1])
        ends = np.fromiter((((int(x) << 32) + total - 1) // total for x in cdf), np.float64) / Q
    else:
        ends = cdf / cdf[-1]
    return ids, ends, split


def difference(ref, test):
    i, c, _ = ref
    j, d, _ = test
    a, b = np.diff(c, prepend=0), np.diff(d, prepend=0)
    _, x, y = np.intersect1d(i, j, assume_unique=True, return_indices=True)
    same = np.maximum(0, np.minimum(c[x], d[y]) - np.maximum(c[x] - a[x], d[y] - b[y])).sum()
    return dict(
        tv=max(0.0, 1 - np.minimum(a[x], b[y]).sum()),
        redraw=max(0.0, 1 - same),
        d_low=float(b[j < 2048].sum() - a[i < 2048].sum()),
        d_eos=float(b[j == 11].sum() - a[i == 11].sum()),
        different_set=int(len(i) != len(j) or not np.array_equal(i, j)),
        singleton_flip=int((len(i) == 1) != (len(j) == 1)),
    )


def project(hidden, head, norm, epsilon, mixed):
    x = F.rms_norm(hidden, (2688,), norm, epsilon)
    packed = x.bfloat16().float()
    return F.linear(x, head), F.linear(packed, head), F.linear(packed, mixed)


def stats(reference, candidate, table):
    rows = []
    for gold, ideal, x in zip(*reference, candidate.numpy(), strict=True):
        score = nucleus(x, table)
        dist = difference(ideal, score)
        ratio = x.astype(np.float64) - gold
        prob = np.exp(gold.astype(np.float64) - gold.max())
        prob /= prob.sum()
        kl = np.log((prob * np.exp(ratio)).sum()) - (prob * ratio).sum()
        dist.update(
            kl=float(kl),
            top1=int(gold.argmax() != x.argmax()),
            top_tie=int((x == x.max()).sum() > 1),
            split_tie=int(score[2]),
        )
        rows.append(dist)
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    for k in ("tv", "kl"):
        means[k + "_p95"] = float(np.quantile([r[k] for r in rows], 0.95))
    return means


def exact(gold):
    return gold.numpy(), [nucleus(row) for row in gold.numpy()]


def pack(x, center):
    return (x - center).bfloat16().float()


def check_kernel(table):
    # Compile just the device-independent functions. This also keeps validation
    # of the weight proxy separate from the matrix quantization model.
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "verify.so"
        source = Path(__file__).with_name("sampling_math.cpp")
        subprocess.run(["g++", "-std=c++20", "-O3", "-fPIC", "-shared", str(source), "-o", str(lib)], check=True)
        kernels = ctypes.CDLL(str(lib))
    ptr = ctypes.c_void_p
    u32 = ctypes.c_uint32
    kernels.tail_keys.argtypes = [ptr, u32]
    kernels.tail_keys.restype = None
    cuts = np.empty(24 << 16, dtype=np.uint32)
    kernels.tail_keys(cuts.ctypes.data, cuts.size)
    # Exhaust every Q16 maximum in [0,24). Check both that each
    # threshold has an exact BF16 representation and that the tail
    # bound never drops any key nearer than 16 from the maximum.
    bits = np.where(cuts >= 32768, cuts ^ 32768, cuts ^ 65535)
    thresholds = (bits << 16).view(np.float32)
    np.testing.assert_array_equal(thresholds, (np.arange(cuts.size) >> 13) / 8 - 16)
    assert np.all(thresholds * 65536 <= np.arange(cuts.size) - (16 << 16))
    assert table[16 << 16] <= (1 << 17)
    kernels.rates.argtypes = [ptr, ptr, u32, ctypes.c_int32, u32, ptr]
    kernels.rates.restype = None
    lut = LUT.astype(np.uint32)
    raw = np.arange(65536, dtype=np.uint16)
    logits = (raw.astype(np.uint32) << 16).view(np.float32)
    for peak in (-10, 0, 5, 16, 24, 32, 48, 128):
        keep = (logits >= -128) & (logits <= peak)
        bits = raw[keep]
        observed = np.empty(bits.size, dtype=np.uint64)
        kernels.rates(observed.ctypes.data, bits.ctypes.data, bits.size, peak << 16, SCALE, lut.ctypes.data)
        delta = (peak << 16) - (logits[keep] * 65536).astype(np.int64)
        np.testing.assert_array_equal(table[np.minimum(delta, len(table) - 1)], observed)
    kernels.draws.argtypes = [ptr, ptr, u32, u32]
    kernels.draws.restype = None
    seeds = np.random.default_rng(6160).integers(0, 1 << 63, size=128, dtype=np.uint64)
    seeds[:4] = 0, 1, 2, (1 << 63) - 1
    values = np.empty((seeds.size, 65536), dtype=np.uint32)
    kernels.draws(values.ctypes.data, seeds.ctypes.data, *values.shape)
    counts = np.bincount((values >> 24).flatten(), minlength=256)
    expected = values.size / len(counts)
    x = values.astype(np.float64) / Q - 0.5
    print(
        json.dumps(
            dict(
                draws=values.size,
                chi_square_255=float(np.square(counts - expected).sum() / expected),
                mean=float(x.mean() + 0.5),
                rho_next=float(12 * (x[:, 1:] * x[:, :-1]).mean()),
                rho_neighbor=float(12 * (x[1:] * x[:-1]).mean()),
                below_p=float((values / Q < P).mean()),
            )
        ),
        flush=True,
    )


def check(table):
    assert table[0] == (1 << 40)
    assert table[-1] == 0
    assert table[-2] == 0
    for sample in ([9.0, 9.0, 9.0, 6.0], [1.0, 1.0, 1.0] + [0.0] * 17, [34.0, -35.0, -10.0], [0.0] * 131072):
        row = np.asarray(sample, dtype=np.float32)
        scored = nucleus(row, table)
        assert np.array_equal(scored[0], nucleus(row)[0])
        assert scored[1][-1] == 1
        assert difference(scored, scored)["redraw"] < 1e-13
    assert len(scored[0]) == math.ceil(len(row) * P) and scored[2]


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    table = exponential()
    check(table)
    check_kernel(table)
    if "agent" in args.suites and not args.agent_hidden:
        raise ValueError("Provide --agent-hidden for the agent control")
    model = Checkpoint(args.weights)
    q = quantizer(args.threads)
    self_test(q)
    head = model.weight("lm_head.weight")
    mixed = q(head)
    mixed.view(4, 32768, 2688)[:, :2048] = head.view(4, 32768, 2688)[:, :2048]
    norm = model.weight("backbone.norm_f.weight")
    for name in args.suites:
        data = torch.load(args.goldens / (name + ".pt"), weights_only=True, mmap=True)
        mask = data["score_mask"]
        if name in ("agent", "short"):
            if name == "agent":
                states = torch.load(args.agent_hidden, weights_only=True, mmap=True)
                hidden = states[-1, data["positions"]]
            else:
                hidden = data["hidden"][-1]
            gold, bf, mix = project(hidden, head, norm, model.config.layer_norm_epsilon, mixed)
            assert torch.equal(gold.argmax(-1), data["logits"].argmax(-1))
            gold, bf, mix = gold[mask], bf[mask], mix[mask]
            variants = {
                "norm_only": (bf, None),
                "mixed_float": (mix, None),
                "weight_only": (
                    F.linear(F.rms_norm(hidden, (2688,), norm, model.config.layer_norm_epsilon), mixed)[mask],
                    None,
                ),
                "bf16": (pack(bf, 0), table),
                "bf16_center20": (pack(bf, 20), table),
                "bf16_center24": (pack(bf, 24), table),
            }
        else:
            gold = data["logits"][mask].float()
            mix = gold
            variants = {}
        assert torch.isfinite(gold).all()
        ref = exact(gold)
        variants.update(raw_pack=(pack(gold, 0), table), raw_center=(pack(gold, 24), table))
        for delta in (0, 16, 20, 24, 28, 32):
            variants[f"pack{delta}"] = (pack(mix, delta), table)
        print(
            json.dumps(
                dict(
                    name=name,
                    n=len(gold),
                    peak=gold.amax(-1).mean().item(),
                    singletons=sum(len(row[0]) == 1 for row in ref[1]),
                )
            ),
            flush=True,
        )
        for key, (x, t) in variants.items():
            print(json.dumps(dict(name=name, variant=key, **stats(ref, x, t))), flush=True)
        for delta in (0, 20, 24):
            x = pack(mix, delta)
            print(json.dumps(dict(name=name, variant=f"q40_{delta}", **stats(exact(x), x, table))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("goldens", type=Path)
    p.add_argument("--agent-hidden", type=Path)
    p.add_argument("--suites", nargs="+", default=["short", "long", "max"])
    p.add_argument("--threads", type=int, default=3)
    main(p.parse_args())
