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
    """M4_SYNTHETIC_DISTINCT_EXPERTS=N adds a _dN suffix: the goldens of the N-distinct-expert weights."""
    n = int(os.environ.get("M4_SYNTHETIC_DISTINCT_EXPERTS", "0"))
    return Path(trace_dir) / (GOLDEN_FMT.format(seed=seed, quant=quant) + (f"_d{n}" if n else ""))


def generate(trace_dir: str, num_layers: int, n_tokens: int, seed: int, quant: str, cfg=None, bank_root=None) -> Path:
    """Golden KV caches for the first num_layers layers, through the reference and weights seams (reference/)."""
    from models.demos.minimax_m4.reference import golden
    from models.demos.minimax_m4.reference.weights_source import load_config, load_weights
    from models.demos.minimax_m4.tt.weights import index_perm, latent_perm

    meta = json.loads((Path(trace_dir) / "metadata.json").read_text())
    tokens = torch.tensor(meta["token_ids"][:n_tokens], dtype=torch.long)
    assert len(tokens) == n_tokens, f"trace has {len(tokens)} tokens < {n_tokens}"
    cfg = cfg or load_config()
    w = load_weights(
        cfg, layers=list(range(num_layers)), expert_quant=None if quant == "none" else quant, seed=seed, root=bank_root
    )
    _, outs = golden.forward_layers(cfg, w, golden.embed(cfg, w, tokens), range(num_layers))
    lp, ip = latent_perm(cfg.head_dim, cfg.rotary_dim), index_perm(cfg.idx_dim, cfg.idx_rotary_dim)
    out = golden_dir(trace_dir, seed, quant)
    out.mkdir(exist_ok=True)
    for l, o in outs.items():
        torch.save(
            {
                "latent": o.kv_rows[:, lp].contiguous().bfloat16(),
                "index_k": o.index_keys[:, ip].contiguous().bfloat16(),
            },
            out / f"L{l}.pt",
        )
    (out / "meta.json").write_text(
        json.dumps(
            {
                "num_layers": num_layers,
                "tokens": n_tokens,
                "seed": seed,
                "quant": quant,
                "order": "device (latent_perm / index_perm)",
            }
        )
    )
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
    # M4_KV_CHECK_LAYERS="a-b": only golden layers a..b (multi-host: a process reads only its own host's chips).
    lo, hi = 0, meta["num_layers"] - 1
    if os.environ.get("M4_KV_CHECK_LAYERS"):
        lo, hi = (int(x) for x in os.environ["M4_KV_CHECK_LAYERS"].split("-"))
        hi = min(hi, meta["num_layers"] - 1)
    for l in range(lo, hi + 1):
        g = torch.load(gdir / f"L{l}.pt")
        raws = prod._read_chunks(table, device_map, 0, l, slot_id, range(0, n, LATENT_ENTRY_TOKENS))
        lat = torch.cat([dec_lat(r) for r in raws])
        raws = prod._read_chunks(table, device_map, 1, l, slot_id, range(0, n, INDEX_ENTRY_TOKENS))
        keys = torch.cat([prod._decode_bfp8_chunk(bytes(r), 128) for r in raws])
        pl, rl = _pcc(g["latent"][:n], lat)
        pk, rk = _pcc(g["index_k"][: n // 4], keys)
        logger.info(
            f"[m4 kv check] slot {slot_id} L{l} (n={n}): latent PCC {pl:.6f} rel_L2 {rl:.4f} | "
            f"index_k PCC {pk:.6f} rel_L2 {rk:.4f}"
        )
        mins["latent"], mins["index_k"] = min(mins["latent"], pl), min(mins["index_k"], pk)
    return mins


def load_device_map(path: str) -> dict:
    """{(mesh_id, chip_id): asic unique id} from the runner's device map (text "mesh chip uid" lines, or JSON)."""
    raw = Path(path).read_text()
    try:
        return {tuple(int(x) for x in k.split(":")): int(v) for k, v in json.loads(raw).items()}
    except json.JSONDecodeError:
        return {(int(m), int(c)): int(u) for m, c, u in (ln.split() for ln in raw.splitlines() if ln.strip())}


def dump_slot_kv(table_path: str, device_map_path: str, slot_id: int, n_tokens: int, layers, out: str) -> str:
    """Read one slot's KV for positions [0, n_tokens) through the KV chunk table, the bytes the KVM migrates, and
    save {"L<l>": {"latent_raw" uint8 [n, row bytes], "latent" fp32 [n, 256] (fp8: subnormals flushed, the device
    convention), "index_k" fp32 [n/4, 128]}} in DEVICE channel order (latent [V192 | rope64 interleaved], index_k
    rotary_permutation(128, 64)). Device-less (UMD DRAM reads); safe while the runner serves. For P/D gate (b):
    compare decode's imported rows against these (exact after FTZ expected; the migration is a byte copy)."""
    import ttnn
    from models.demos.common.prefill.runners import prefill_producer as prod

    table = ttnn.experimental.disaggregation.import_from_protobuf_file(table_path)
    dmap = load_device_map(device_map_path)
    n_idx = n_tokens // 4
    res = {"meta": {"slot": slot_id, "tokens": n_tokens, "table": table_path, "order": "device"}}
    for l in layers:
        raws = prod._read_chunks(table, dmap, 0, l, slot_id, range(0, n_tokens, LATENT_ENTRY_TOKENS))
        lat_raw = torch.cat(
            [torch.frombuffer(bytearray(bytes(r)), dtype=torch.uint8).reshape(LATENT_ENTRY_TOKENS, -1) for r in raws]
        )[:n_tokens]
        fp8 = lat_raw.shape[1] == 256
        lat = lat_raw.view(torch.float8_e4m3fn if fp8 else torch.bfloat16).float()
        if fp8:
            lat = torch.where(lat.abs() < 2**-6, torch.zeros_like(lat), lat)
        entry = {"latent_raw": lat_raw.clone(), "latent": lat}
        if table.num_configs() > 1 and n_idx:
            raws = prod._read_chunks(
                table,
                dmap,
                1,
                l,
                slot_id,
                range(0, -(-n_tokens // INDEX_ENTRY_TOKENS) * INDEX_ENTRY_TOKENS, INDEX_ENTRY_TOKENS),
            )
            entry["index_k"] = torch.cat([prod._decode_bfp8_chunk(bytes(r), 128) for r in raws])[:n_idx]
        res[f"L{l}"] = entry
        logger.info(
            f"[m4 kv dump] slot {slot_id} L{l}: latent {tuple(lat.shape)} ({'fp8' if fp8 else 'bf16'}), "
            f"index_k {tuple(entry['index_k'].shape) if 'index_k' in entry else None}"
        )
    torch.save(res, out)
    logger.info(f"[m4 kv dump] -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="m4ref golden caches (default), or --dump a slot's KV through the table")
    ap.add_argument("--trace-dir")
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--quant", default="bf4")
    ap.add_argument("--dump", metavar="OUT.pt", help="dump slot --slot's KV [0, --tokens) for layers 0..--layers-1")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--first-layer", type=int, default=0, help="--dump layers --first-layer .. --layers-1")
    ap.add_argument("--table", default=os.environ.get("PREFILL_MIGRATION_TABLE_PATH"))
    ap.add_argument("--device-map", default=os.environ.get("PREFILL_MIGRATION_DEVICE_MAP_PATH"))
    a = ap.parse_args()
    if a.dump:
        dump_slot_kv(a.table, a.device_map, a.slot, a.tokens, range(a.first_layer, a.layers), a.dump)
    else:
        assert a.trace_dir, "--trace-dir is required to generate goldens"
        generate(a.trace_dir, a.layers, a.tokens, a.seed, a.quant)
