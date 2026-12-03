# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (the device guard must stay above the ttnn import)
"""dnij port T1 / T2 / T3 on the device (DS41F-0183, STUDY.md 5(d)). NOT RUN YET: written on host 29 without a device run
(CPU-only session, 12-03); the first run on host 30 is its own test.

The adapter ``deepseek_v41_flash_dnij`` is built as the runner builds it (their tests/bringup/contract/caches.build), the
prompt's migrated prefix [0, S) is sent as tt-d-gen sends it (chunks of DNIJ_CHUNK from 0; slot word bit 29 on every
chunk, bit 28 on the chunks covering the prefix's last 2,541 positions -- decoder_cone.is_decoder_chunk --, bit 30 on the
last), and the export is read THROUGH THE KV CHUNK TABLE over UMD (read_dram_umd), as the KV Manager reads it.

  T3 (always): every (config, layer, 32-row chunk) of slot 0 the table maps, read from the FIRST and the LAST chip of its
     device group, equals the export tensor's rows on the device (to_torch of chip 0) -- value-exact (bf16 RM rows are the
     bytes; bfp8 tiles decoded by the producer's decoder). Run once with V41_EXPORT_CP2=1 (both chip-major halves, the ring's
     layout) and once without.
  T1 (DNIJ_TRACE holds cache.pt, V41_EXPORT_CP2 unset): PCC per (config, layer) against model.py's golden laid out the
     ring's way (``_expected``: our test_v41_kv_export.py's); pass = worst >= DNIJ_TEST_PCC, and the per-layer log no worse
     than the control's (our prefill on the same golden, test_v41_kv_export.py) minus noise.
  T2 (DNIJ_TRACE = a dir with meta.json only: {"S": S', "prompt_ids_file": ...}): DNIJ_DUMP=<file> saves the table read
     back; dnij_compare.py compares two dumps (exact vs off; theirs vs ours' V41_TEST_DUMP) over the rows the ring reads.

Env: BRINGUP_SPEC (the 1017 spec), DS41_DECODER_SKIP=exact|off, DS41_SKIP_TAIL_START=end, DS41_KV_BLOCK_SIZE=128 (the shim
refuses other settings); DNIJ_TRACE, DNIJ_CHUNK (5120), DNIJ_MAXSEQ (default: S rounded up to whole chunks), DNIJ_TEST_PCC
(0.97), DNIJ_DUMP, DNIJ_COMPILE=1 (run the shim's compile first: their warm-up kinds + ours, >= 2 chunks of capacity).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

if getattr(sys.modules.get("ttnn"), "__dnij_stub__", False):  # (collected next to the CPU T0 files: never mix)
    pytest.skip("device test: not with the CPU T0 stub ttnn", allow_module_level=True)

import ttnn  # noqa: E402
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec  # noqa: E402
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter  # noqa: E402
from models.demos.common.prefill.prefix_reuse import DECODER_CHUNK_FLAG, LAST_CHUNK_FLAG, MARKED_FLAG  # noqa: E402
from models.demos.common.prefill.runners.migration import serialize_device_map  # noqa: E402
from models.demos.common.prefill.runners.prefill_producer import _decode_kv_chunk, _resolve_unique_id  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41 import decoder_cone  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.kv_export import GROUPS, RING, cp2_split, table_rows  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnij_compare import pcc  # noqa: E402

SPEC = spec()
pytestmark = device_timeout(SPEC)
TRACE = os.environ.get("DNIJ_TRACE", "/mnt/tt-data/sdawle/dsv41_golden/prefill_trace_n4096_1536_L40_1017")
CHUNK = int(os.environ.get("DNIJ_CHUNK", "5120"))
MIN_PCC = float(os.environ.get("DNIJ_TEST_PCC", "0.97"))
DUMP = os.environ.get("DNIJ_DUMP")
COMPILE = os.environ.get("DNIJ_COMPILE", "0") == "1"
WIDTHS = {"swa_window": 512, "csa_unified": 512, "index_k": 128}


def burst(S: int, chunk: int, slot: int = 0) -> list:
    """[(slot word, start, end)] of a burst whose migrated prefix is S, as tt-d-gen marks it (pd_decoder_cone 2541)."""
    out = []
    for s in range(0, S, chunk):
        e = min(s + chunk, S)
        w = slot | MARKED_FLAG
        w |= LAST_CHUNK_FLAG if e == S else 0
        w |= DECODER_CHUNK_FLAG if decoder_cone.is_decoder_chunk(e, S) else 0
        out.append((w, s, e))
    return out


# copied from tt-metal-1017-serve @ fddc0529841, models/demos/deepseek_v3_d_p/tests/pcc/test_v41_kv_export.py:60-77
def _expected(gold: dict, cfg, S: int) -> dict:
    """{(group, layer): [rows, width]} as the ring holds it after a prefill of S tokens (seed_from_snapshot's layout)."""
    out = {}
    for L in range(cfg.n_layers):
        r = cfg.role(L)
        win = torch.zeros(RING, 512)
        if L in gold:
            w = gold[L]["window_kv_cache"][0].float()
            for q in range(max(0, S - 128), S):
                win[q % RING] = w[q % 128]
        if not r.compress_ratio:
            out[("swa_window", L)] = win
            continue
        src = gold[r.kv_source]
        out[("csa_unified", L)] = torch.cat([win, src["compress_kv_cache"][0].float()], 0)
        if r.index_source == L:
            out[("index_k", L)] = src["index_k_cache"][0].float()
    return out


@mesh_parametrize
def test_dnij_port_export(mesh_device, tmp_path):
    if mesh_device is None:
        pytest.skip("device test")
    meta = json.load(open(os.path.join(TRACE, "meta.json")))
    S = int(meta["S"])
    ids = [int(v) for v in open(meta["prompt_ids_file"]).read().replace("\n", ",").split(",") if v.strip()][:S]
    assert len(ids) == S and S % 128 == 0, (len(ids), S)  # (a migrated prefix is a multiple of the 128-token block)
    maxseq = int(os.environ.get("DNIJ_MAXSEQ") or -(-S // CHUNK) * CHUNK)
    mesh = tuple(int(v) for v in mesh_device.shape)

    # the runner's construction (their caches.build; prefill_runner.main)
    adapter = get_adapter("deepseek_v41_flash_dnij")
    hf = adapter.load_hf_config()
    hf.max_seq_len = maxseq
    params = PrefillRunParams(
        mesh_shape=mesh,
        num_layers=40,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=maxseq,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True,
        weight_cache_path=adapter.weight_cache_path(mesh),
    )
    rt = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf, params=params)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    acks = []
    rt.set_layer_completion_sink(lambda layer, rid: acks.append((layer, rid)))
    if COMPILE:
        rt.compile(kv)

    words = burst(S, CHUNK)
    logger.info(
        f"[dnij port] S' {S}, chunk {CHUNK}, capacity {maxseq}, DECODER_SKIP={rt.skip_mode}, CP2 {cp2_split()}: chunks "
        + ", ".join(
            f"[{s},{e}) {'D' if w & DECODER_CHUNK_FLAG else 'E'}{'L' if w & LAST_CHUNK_FLAG else ''}"
            for w, s, e in words
        )
    )
    for j, (w, s, e) in enumerate(words):
        inp = rt.make_chunk_input(ids[s:e], s)
        t0 = time.time()
        rt.prefill_chunk(inp, kv, slot_id=w, actual_start=s, actual_end=e, request_id=j)
        logger.info(f"[dnij port] chunk {j} [{s}, {e}) in {time.time() - t0:.3f} s (incl. its sync and acks)")
        ttnn.deallocate(inp)
    assert acks == [(L, j) for j in range(len(words)) for L in range(40)], f"{len(acks)} acks"
    if (
        getattr(rt, "export", "on") == "off"
    ):  # 12-03: DNIJ_EXPORT=off is a timing baseline -- no export, nothing to compare
        logger.info("[dnij port] DNIJ_EXPORT=off: timing only; the export / table / golden comparisons are skipped")
        return
    if rt.skip_mode == "exact":
        assert rt.cone_checks and rt.cone_checks[-1][3], f"decoder windows not exact at {S}: {rt.cone_checks}"

    # the table, as the runner exports it (single rank: no gathered layouts needed)
    cfg, exp = kv.cfg, kv.export
    table_path = rt.build_kv_chunk_table(kv, str(tmp_path / "kv_table.pb"))
    map_path = serialize_device_map(mesh_device, str(tmp_path / "device_map.json"))
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(table_path)
    with open(map_path) as f:
        device_map = {tuple(int(x) for x in k.split(":")): int(v) for k, v in json.load(f).items()}
    assert table.num_configs() == len(GROUPS), table.num_configs()

    # T3: every table chunk, from the first and the last chip of its device group, == the export tensor's rows
    host = {name: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float() for name, t in exp.tensors().items()}
    by_id = {id(t): name for name, t in exp.tensors().items()}
    via, bad, n = {}, [], 0
    for g, L, pos, t, b, row in table_rows(exp, cfg, slot=0, prompt_tokens=S):
        loc = table.lookup(L, pos, 0, GROUPS.index(g))
        assert loc.size_bytes, f"no table entry for {g} layer {L} position {pos}"
        nodes = list(table.get_device_group(loc.device_group_index).fabric_node_ids)
        reads = []
        for node in (nodes[0], nodes[-1]):
            raw = ttnn.experimental.disaggregation.read_dram_umd(
                _resolve_unique_id([node], device_map), loc.noc_addr, loc.size_bytes
            )
            reads.append(_decode_kv_chunk(bytes(raw), WIDTHS[g]).float())
        want = host[by_id[id(t)]][b, 0, row : row + 32]
        if not all(torch.equal(r, want) for r in reads):
            bad.append((g, L, pos))
        via.setdefault((g, L), []).append(reads[0])
        n += 1
    logger.info(f"[dnij port T3] {n} table chunks x 2 chips: {len(bad)} differ from the export tensors {bad[:4]}")
    assert not bad, f"{len(bad)} table chunks differ from the export tensors, first {bad[:8]}"
    via = {k: torch.cat(v, 0) for k, v in via.items()}
    if DUMP:
        torch.save({f"{g}:{L}": v for (g, L), v in via.items()}, DUMP)
        logger.info(f"[dnij port] dumped {len(via)} (group, layer) blocks of slot 0 ({S} tokens) to {DUMP}")

    # T1: the golden, laid out the ring's way (plain contract order only)
    gpath = os.path.join(TRACE, "cache.pt")
    if not os.path.exists(gpath):
        assert DUMP, f"{TRACE} has no golden (cache.pt): set DNIJ_DUMP for an A/B dump (T2)"
        return
    if cp2_split():
        logger.info(
            "[dnij port] V41_EXPORT_CP2=1: the table is chip-major; the golden comparison (T1) runs with it unset"
        )
        return
    gold = torch.load(gpath)["layers"]
    want = _expected(gold, cfg, S)
    assert set(via) == set(want), sorted(set(via) ^ set(want))
    worst, worst_key = 1.0, None
    for (g, L), ref in sorted(want.items(), key=lambda kv_: (kv_[0][1], kv_[0][0])):
        got = via[(g, L)][: ref.shape[0]]
        nz = ref.abs().sum(-1) > 0
        p = pcc(ref[nz], got[nz])
        stray = float(got[~nz].abs().max()) if (~nz).any() else 0.0
        logger.info(
            f"[dnij port T1] {g:12s} layer {L:2d}: {int(nz.sum())}/{ref.shape[0]} rows, PCC {p:.6f}, "
            f"max |row| where model.py has none {stray:.3g}"
        )
        if p < worst:
            worst, worst_key = p, (g, L)
    logger.info(f"[dnij port T1] worst PCC {worst:.6f} at {worst_key} (DECODER_SKIP={rt.skip_mode})")
    assert worst >= MIN_PCC, f"worst export PCC {worst:.6f} at {worst_key} < {MIN_PCC}"
