# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 producer KV check: read every layer's latent / index keys through the KV chunk table (the bytes the
KVM would migrate) and score them against golden caches from the m4ref reference.

Goldens (``python -m models.demos.minimax_m4.tt.runners.kv_validation --trace-dir D --layers N --tokens T``) are the
pure reference run on the trace's first T tokens (synthetic weights, seed / expert quant as the runner's), stored in
the DEVICE channel order the table carries: latent [V192 | rope64 interleaved] (latent_perm), index keys in
rotary_permutation(128, 64) order (index_perm). One file per layer under ``<trace>/m4_golden_s<seed>_<quant>/``.

Pure reference, not teacher-forced: layer l's golden input is the reference's own layer l-1 output, so deeper layers
include the inherited drift the runtime test reports (output drift vs pure 0.99 through L3, 0.96 at L4 on random
synthetic stacks). The per-layer gate is the runtime test's teacher-forced one; this check is the end-to-end view
through the migration table.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from loguru import logger

GOLDEN_FMT = "m4_golden_s{seed}_{quant}"
LATENT_ENTRY_TOKENS = 16
INDEX_ENTRY_TOKENS = 128


def golden_dir(trace_dir, seed: int, quant: str) -> Path:
    return Path(trace_dir) / GOLDEN_FMT.format(seed=seed, quant=quant)


def generate(trace_dir: str, num_layers: int, n_tokens: int, seed: int, quant: str) -> Path:
    from m4ref import M4Config, M4Reference

    from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights
    from models.demos.minimax_m4.tt.weights import index_perm, latent_perm

    meta = json.loads((Path(trace_dir) / "metadata.json").read_text())
    tokens = torch.tensor(meta["token_ids"][:n_tokens], dtype=torch.long)
    assert len(tokens) == n_tokens, f"trace has {len(tokens)} tokens < {n_tokens}"
    cfg = M4Config.load()
    w = BankedSyntheticM4Weights(cfg, seed=seed, layers=list(range(num_layers)), quant=None if quant == "none" else quant)
    m = M4Reference(cfg, w)
    _, outs = m.forward_layers(m.embed(tokens), range(num_layers))
    lp, ip = latent_perm(cfg.head_dim, cfg.rotary_dim), index_perm(cfg.idx_dim, cfg.idx_rotary_dim)
    out = golden_dir(trace_dir, seed, quant)
    out.mkdir(exist_ok=True)
    for l, o in outs.items():
        torch.save({"latent": o.kv_rows[:, lp].contiguous().bfloat16(), "index_k": o.index_keys[:, ip].contiguous().bfloat16()},
                   out / f"L{l}.pt")
    (out / "meta.json").write_text(json.dumps({"num_layers": num_layers, "tokens": n_tokens, "seed": seed,
                                               "quant": quant, "order": "device (latent_perm / index_perm)"}))
    logger.info(f"[m4 golden] {num_layers} layers x {n_tokens} tokens -> {out}")
    return out


def _pcc(a: torch.Tensor, b: torch.Tensor):
    a, b = a.float().flatten(), b.float().flatten()
    pcc = torch.corrcoef(torch.stack((a, b)))[0, 1].item()
    rel = ((b - a).norm() / a.norm().clamp_min(1e-30)).item()
    return pcc, rel


def read_slot_kv_and_check_pcc(table, device_map, slot_id: int, real_len: int, trace_dir) -> dict:
    """{"latent": min PCC over layers, "index_k": min PCC over layers} for one slot, read through the table."""
    from models.demos.common.prefill.runners import prefill_producer as prod

    seed = int(os.environ.get("M4_SEED", "51"))
    quant = os.environ.get("M4_REF_EXPERT_QUANT", "bf4")
    gdir = golden_dir(trace_dir, seed, quant)
    meta = json.loads((gdir / "meta.json").read_text())
    n = min(real_len, meta["tokens"])
    n -= n % INDEX_ENTRY_TOKENS
    assert n > 0, f"slot {slot_id}: real_len {real_len} shorter than one index_k entry"
    def dec_lat(raw):
        fp8 = len(raw) == LATENT_ENTRY_TOKENS * 256  # 4096 B fp8 entry, 8192 B bf16
        x = torch.frombuffer(bytearray(bytes(raw)), dtype=torch.uint8)
        x = x.view(torch.float8_e4m3fn if fp8 else torch.bfloat16).reshape(-1, 256).float()
        # The device's fp8 convention flushes subnormals (|x| < 2^-6); torch's e4m3fn decodes them.
        return torch.where(x.abs() < 2**-6, torch.zeros_like(x), x) if fp8 else x

    mins = {"latent": 1.0, "index_k": 1.0}
    for l in range(meta["num_layers"]):
        g = torch.load(gdir / f"L{l}.pt")
        raws = prod._read_chunks(table, device_map, 0, l, slot_id, range(0, n, LATENT_ENTRY_TOKENS))
        lat = torch.cat([dec_lat(r) for r in raws])
        raws = prod._read_chunks(table, device_map, 1, l, slot_id, range(0, n, INDEX_ENTRY_TOKENS))
        keys = torch.cat([prod._decode_bfp8_chunk(bytes(r), 128) for r in raws])
        pl, rl = _pcc(g["latent"][:n], lat)
        pk, rk = _pcc(g["index_k"][: n // 4], keys)
        logger.info(f"[m4 kv check] slot {slot_id} L{l} (n={n}): latent PCC {pl:.6f} rel_L2 {rl:.4f} | "
                    f"index_k PCC {pk:.6f} rel_L2 {rk:.4f}")
        mins["latent"], mins["index_k"] = min(mins["latent"], pl), min(mins["index_k"], pk)
    return mins


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--quant", default="bf4")
    a = ap.parse_args()
    generate(a.trace_dir, a.layers, a.tokens, a.seed, a.quant)
