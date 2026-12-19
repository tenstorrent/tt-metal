# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Useful work per TP4 chip for an ordered, causal prefill chunk."""

from collections import Counter

from ..roofline import GBPS, HEAD_VOCAB, VISITS, H, K, Q, fpu_s, prefill_macs, weights


def stage_bounds(
    length,
    start=0,
    unions=None,
    *,
    scaled=True,
    mhz=1350,
    paired_visits=0,
    float_ring=False,
    byte_kv=False,
    expanded_prefix=0,
    low_wo=False,
    low_x=False,
    fused_output=False,
):
    """Return milliseconds by stage. If unions are absent, give the all-expert weight scenario."""
    if paired_visits not in range(len(VISITS) + 1):
        raise ValueError("Invalid count of paired KV visits")
    if not 0 <= expanded_prefix <= paired_visits or (expanded_prefix and not byte_kv):
        raise ValueError("An expanded prefix must fit within the paired cache")
    macs = prefill_macs(length, start)
    if unions is None:
        unions = [min(128, length * 8)] * len(VISITS)
    if len(unions) != len(VISITS) or any(not 8 <= n <= min(128, length * 8) for n in unions):
        raise ValueError("Expected 48 valid expert union sizes")
    work = Counter(
        front_qkv=macs["qkv_gate_rel_sink"] + 3 * macs["controllers"] // 4,
        mlp_mix=macs["controllers"] // 4,
        attention=macs["global_attn"] + macs["local_attn"] + macs["relative"],
        project=macs["output"],
        experts=macs["router"] + macs["gate_up"] + macs["down"],
        other=macs["head"],
    )
    assert work.total() == macs.total()
    read = Counter(other=length * H * 2 + H * HEAD_VOCAB * 2 // 4 + H * 8)
    # Useful bytes read, counting each distinct state once within a stage.
    # This omits writes, extra tile padding, transient cache traffic and
    # rereads by replicas, including expert weights in later waves.
    x = 4 * H * length
    blocks = 1
    for v, idx in enumerate(VISITS):
        if v in (18, 30):
            blocks = 2
        ctrl = 18 <= v < 42
        full = idx % 6 == 5
        save = idx % 6 == 0
        w = weights(idx, ctrl, unions[v])
        post = H * 4 * (2 + ctrl)
        read["front_qkv"] += (
            w["residual"] - post + w["qkv_gate_rel_sink"] + 3 * w["controllers"] // 4 + x * (blocks + 2 * ctrl)
        )
        read["mlp_mix"] += post + w["controllers"] // 4 + x * (blocks + save + 2 * ctrl)
        low_bytes = 1 if byte_kv and v >= expanded_prefix else 2
        read["attention"] += (
            w["conv_clip_bias"]
            - 4 * 4 * 2 * H
            + length * 2240 * 4
            + (start if full else min(start, 1023)) * 2 * K * (2 + (v < paired_visits) * low_bytes)
        )
        read["attention"] += min(start, 3) * 2 * K * (4 if float_ring else 2)
        read["project"] += w["output"] + length * Q * 2 * (1 + low_wo)
        read["experts"] += w["router"] + w["gate_up"] + w["down"] + int(scaled) * 1024 + length * H * 2 * (1 + low_x)
        for name, base in (("attn_tp_conv", not save), ("mlp_tp_conv", True)):
            read[name] += x * (1 + base) + 4 * H * (4 + min(3, start))
        blocks += save
    if fused_output:
        # Direct WO→reducer delivery eliminates the tiled FP32 partial read.
        work["project_tp_conv"] = work.pop("project")
        read["project_tp_conv"] = read.pop("project") + read.pop("attn_tp_conv") - x * len(VISITS)
    return {k: dict(fpu=fpu_s(work[k], mhz, 4) * 1000, dram=n / (GBPS * 1e6)) for k, n in read.items()}
