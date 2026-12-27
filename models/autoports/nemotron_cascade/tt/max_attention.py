# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Offline FP32 SDPA replay of a tt.max_suffix capture. CPU tensors only."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def weights(root, index):
    keys = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    result = []
    for name in ("norm.weight", *(f"mixer.{c}_proj.weight" for c in "qkvo")):
        key = f"backbone.layers.{index}.{name}"
        with safe_open(root / keys[key], framework="pt", device="cpu") as file:
            result.append(file.get_tensor(key).float())
    return result


def compare(x, y):
    x, y = x.float(), y.float()
    assert x.shape == y.shape
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Nonfinite input or output")
    err = x - y
    norms = torch.linalg.vector_norm
    rel = norms(err.flatten(1), dim=1) / norms(y.flatten(1), dim=1).clamp_min(1e-12)
    return dict(
        rel=float(norms(err) / norms(y).clamp_min(1e-12)),
        worst=float(rel.max()),
        worst_row=int(rel.argmax()),
        max_abs=float(err.abs().max()),
    )


def sdpa(q, k, v, pos, suffix_start, block):
    """FP32 causal attention in 16-head groups, independent of device page order and stripe tree."""
    paths, rows, heads, width = q.shape
    assert heads == 32 and width == 128 and k.shape == v.shape and k.shape[:1] == (2,)
    assert pos.shape == (rows,) and int(pos.max()) < k.shape[1]
    outputs = []
    measures = []
    for group in range(2):
        z = q[:, :, group * 16 : (group + 1) * 16].reshape(-1, width).float()
        queries = pos.repeat_interleave(16).repeat(paths)
        peak = torch.full((len(z),), -torch.inf)
        peak_at = torch.full_like(queries, -1)
        den = torch.zeros_like(peak)
        recent = torch.zeros_like(peak)
        num = torch.zeros_like(z)
        for start in range(0, int(pos.max()) + 1, block):
            end = min(start + block, int(pos.max()) + 1)
            logits = z @ k[group, start:end].float().T
            logits.mul_(1.0 / math.sqrt(width))
            if end > int(pos.min()) + 1:
                logits.masked_fill_(torch.arange(start, end)[None] > queries[:, None], -torch.inf)
            largest, where = logits.max(-1)
            peak_at = torch.where(largest > peak, where + start, peak_at)
            maximum = torch.maximum(largest, peak)
            correction = (peak - maximum).exp()
            p = logits.sub_(maximum[:, None]).exp_()
            den = den * correction + p.sum(-1)
            recent *= correction
            if end > suffix_start:
                recent += p[:, max(0, suffix_start - start) :].sum(-1)
            num.mul_(correction[:, None]).addmm_(p, v[group, start:end].float())
            peak = maximum
        outputs.append((num / den[:, None]).reshape(paths, rows, 16, width))
        stats = torch.stack((peak, 1 / den, recent / den, peak_at.float()), -1)
        measures.append(stats.reshape(paths, rows, 16, 4))
    return torch.cat(outputs, 2), torch.cat(measures, 2)


def logical(cache, table):
    cache = cache.reshape(2, -1, 128, 128)
    assert 0 <= table.min() and table.max() < cache.shape[1] and len(table.unique()) == len(table)
    result = cache.index_select(1, table).flatten(1, 2)
    for part in result.split(16384, dim=1):
        if not torch.isfinite(part).all():
            raise ValueError("Nonfinite KV cache")
    return result


def query_rows(qkv):
    return qkv[:, :, :1024].permute(1, 0, 2).reshape(qkv.shape[1], 32, 128).float()


def audit(path, checkpoint, layer, positions, block, exact_tail):
    start_time = time.monotonic()
    data = load(path / f"attn-{layer}.pt")
    qkv = data["qkv"]
    first = int(data["start"])
    prior = load(path / f"residual-{layer-1}.pt")
    after = load(path / f"residual-{layer}.pt")
    assert prior.shape == after.shape and prior.shape[1] == 2688
    end = first + len(prior)
    assert end % 128 == 0 and qkv.shape[0] == 4 and qkv.shape[-1] == 1280
    table = data["table"].reshape(-1)[: end // 128].long()
    assert len(table) == end // 128
    k, v = [logical(data[key], table) for key in ("k", "v")]
    mixed = data["mixed"][:, :, :1024]
    n = qkv.shape[1]
    assert mixed.shape == (4, n, 1024) and 0 < n < len(prior)
    added = torch.cat((k[:, first : first + n], v[:, first : first + n]), dim=-1)
    stored = qkv[:, :, 1024:]
    for rows in (stored[::2], stored[1::2]):
        if not torch.equal(rows, added):
            raise ValueError(f"Layer {layer} projected KV disagree with appended rows: {(rows!=added).sum().item()}")
    if "k_low" in data:
        kl = logical(data["k_low"], table)
        for rows in (data["projected_low"][::2], data["projected_low"][1::2]):
            if not torch.equal(rows, kl[:, first : first + n]):
                raise ValueError("Low projected K disagrees with appended rows")
        # FP32 direct replay includes the second-order Q_lo @ K_lo
        # term. The original device split omits it. Grid-based
        # K variants include it exactly or via the rounded query.
        k = k.float() + kl.float()
    if "v_low" in data:
        vl = logical(data["v_low"], table)
        for rows in (data["projected_v_low"][::2], data["projected_v_low"][1::2]):
            if not torch.equal(rows, vl[:, first : first + n]):
                raise ValueError("Low projected V disagrees with appended rows")
        v = v.float() + vl.float()
    if not positions:
        positions = [first, first + n - 1, first + n, end - 1]
    pos = torch.tensor(positions)
    rows = pos - first
    assert int(rows.min()) >= 0 and int(rows.max()) < len(prior)
    pref = rows < n
    gamma, qw, kw, vw, ow = weights(checkpoint, layer)
    norm = F.rms_norm(prior.float(), (2688,), gamma, 1e-5)
    qref = F.linear(norm[rows], qw).reshape(-1, 32, 128)
    # Fused decode does not materialize Q or the mixer result in DRAM.
    # Estimate its Q by rounding with the recorded precision policy.
    # This approximation excludes matmul alignment and RMS kernel errors.
    mode = int(data.get("attention_mode", 0))

    def rounded(x, two):
        h = x.bfloat16().float()
        return h + (x - h).bfloat16().float() if two else h

    if mode == 4:
        source = norm[rows].reshape(len(rows), -1, 8)
        peak = torch.frexp(source.abs().amax(-1, keepdim=True)).exponent - 1
        step = torch.exp2((peak - 3).float())
        high = (source / step).round() * step
        operand = (high.bfloat16().float() + (source - high).bfloat16().float()).flatten(1)
    else:
        operand = rounded(norm[rows], mode >= 1)
    approx = rounded(F.linear(operand, qw), mode >= 3).view(-1, 32, 128)
    result = {"attention_mode": mode}
    if pref.any():
        realq = query_rows(qkv[:, rows[pref]])
        result["prefill_q_vs_fp32"] = compare(realq, qref[pref])
        result["prefill_q_vs_rounded"] = compare(realq, approx[pref])
        approx[pref] = realq
    repaired = []
    for w, all_rows, label in ((kw, k, "k"), (vw, v, "v")):
        projected = F.linear(norm, w).reshape(-1, 2, 128)
        recorded = all_rows[:, first:end].transpose(0, 1)
        result[f"prefill_{label}"] = compare(recorded[:n], projected[:n])
        result[f"decode_{label}"] = compare(recorded[n:], projected[n:])
        repaired.append(projected.transpose(0, 1))
    print(json.dumps({"layer": layer, "physical_kv_verified": n, "projection": result}), flush=True)
    q = torch.stack((approx, qref))
    expected, mass = sdpa(q, k, v, pos, first, block)
    if exact_tail:
        # Materialize just one FP32 cache at a time. Suffix projections use
        # the captured residuals, keeping all earlier device history fixed.
        k = k.float()
        v = v.float()
        k[:, first:] = repaired[0]
        v[:, first:] = repaired[1]
        suffix, _ = sdpa(q[1:], k, v, pos, first, block)
    rows_out = []
    for j, (absolute, offset) in enumerate(zip(pos.tolist(), rows.tolist(), strict=True)):
        ref = expected[0, j]
        actual = after[offset].float() - prior[offset].float()
        fp = F.linear(ref.flatten(), ow)
        exact_q = F.linear(expected[1, j].flatten(), ow)
        stats = mass[0, j]

        def diff(x, y):
            return compare(x.view(1, -1), y.view(1, -1))["rel"]

        row = dict(
            position=absolute,
            phase="prefill" if offset < n else "decode",
            delta_rel=diff(actual, fp),
            hidden_rel=diff(after[offset], prior[offset] + fp),
            fp32_q_delta_rel=diff(actual, exact_q),
            q_effect=diff(fp, exact_q),
            max_peak=float(stats[:, 0].max()),
            max_probability=float(stats[:, 1].max()),
            mean_probability=float(stats[:, 1].mean()),
            mean_tail_mass=float(stats[:, 2].mean()),
            max_tail_mass=float(stats[:, 2].max()),
            peak_in_tail=int((stats[:, 3] >= first).sum()),
        )
        if exact_tail:
            fully = F.linear(suffix[0, j].flatten(), ow)
            row.update(tail_effect=diff(exact_q, fully), fp32_tail_delta_rel=diff(actual, fully))
        if offset < n:
            m = mixed[:, offset].reshape(32, 128).float()
            row.update(
                mixer_rel=diff(m, ref),
                mixer_rounding=diff(ref.bfloat16().float(), ref),
                mixer_worst_head=compare(m, ref)["worst"],
                mixer_max_abs=float((m - ref).abs().max()),
                o_only=diff(actual, F.linear(m.flatten(), ow)),
            )
        rows_out.append(row)
    elapsed = time.monotonic() - start_time
    print(json.dumps({"layer": layer, "rows": rows_out, "seconds": elapsed}), flush=True)
    return result, rows_out


def self_test():
    torch.manual_seed(432)
    q = torch.randn(2, 5, 32, 128)
    k, v = torch.randn(2, 2, 512, 128).bfloat16()
    pos = torch.tensor([0, 63, 87, 257, 511])
    ans, stats = sdpa(q, k, v, pos, 256, 57)
    mask = torch.arange(512)[None] <= pos[:, None]
    for j in range(2):
        keys = k.float().repeat_interleave(16, dim=0)
        vals = v.float().repeat_interleave(16, dim=0)
        ref = F.scaled_dot_product_attention(q[j].transpose(0, 1), keys, vals, attn_mask=mask)
        torch.testing.assert_close(ans[j], ref.transpose(0, 1), atol=2e-6, rtol=2e-5)
        assert not stats[j, :3, :, 2].count_nonzero()
    assert torch.equal(logical(k, torch.tensor([3, 1, 2, 0])), k.unflatten(1, (4, 128))[:, [3, 1, 2, 0]].flatten(1, 2))
    print("Paged K,V and blockwise CPU sweep matched direct SDPA")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="?")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--block", type=int, default=16384)
    parser.add_argument("--layers", nargs="+", type=int, default=[5, 12, 19, 26, 33, 42])
    parser.add_argument("--positions", nargs="+", type=int)
    parser.add_argument("--exact-tail", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.self_test:
        self_test()
        return
    if not args.snapshot:
        parser.error("Set snapshot directory or --self-test")
    checkpoint = (
        args.weights
        or Path(os.environ["TT_METAL_HOME"]).parent
        / "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
    )
    for layer in args.layers:
        audit(args.snapshot, checkpoint, layer, args.positions, args.block, args.exact_tail)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
