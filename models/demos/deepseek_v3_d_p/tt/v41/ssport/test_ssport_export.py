# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ssport on hardware (12-02, DS41F-0181): our runner's REMOTE mode end to end without tt-d-gen -- SsRemoteRuntime gets the golden
prompt's chunks (the last one marked as a burst's last), fetches the rows from ssinghal's server (SSPORT_REMOTE), writes them into
the export, builds the contract's KV chunk table and reads EVERY chunk the ring would ask for back through it (read_dram_umd, as
the KV Manager does). Expected = the same prompt's hand-off blob fetched directly (bit-identical across fetches, DS41F-0181), laid out
the ring's way (test_v41_kv_export._expected). PCC ~1 (keys bfp8) proves the export writes; then a second, longer request on the
same slot checks the host row store path (prefix blocks written locally, the rest remote).

    SSPORT_REMOTE=10.82.97.45 V41_EXPORT_CP2=1 V41_EXPORT_IDX_SHARD=64 V41_EXPORT_CP2_POSITIONS=1044480 V41_EXPORT_READ_SPREAD=32 \\
      V41_PREFILL_DECODER=1 pytest models/demos/deepseek_v3_d_p/tt/v41/ssport/test_ssport_export.py
"""

from __future__ import annotations

import json
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.common.prefill.prefix_reuse import LAST_CHUNK_FLAG, MARKED_FLAG
from models.demos.common.prefill.runners.migration import serialize_device_map
from models.demos.common.prefill.runners.prefill_producer import _decode_kv_chunk, _resolve_unique_id
from models.demos.deepseek_v3_d_p.tests.pcc.test_v41_kv_export import _MESH_CONFIGS, _expected
from models.demos.deepseek_v3_d_p.tt.v41.config import V41Config
from models.demos.deepseek_v3_d_p.tt.v41.kv_export import GROUPS, allocate_v41_kv_export, table_rows
from models.demos.deepseek_v3_d_p.tt.v41.ssport.engine_client import EngineClient
from models.demos.deepseek_v3_d_p.tt.v41.ssport.remote_runtime import SsRemoteRuntime

TRACE = os.environ.get("V41_PREFILL_TRACE", "/mnt/tt-data/sdawle/dsv41_golden/prefill_trace_n4096_1536_L40")
CHUNK = int(os.environ.get("V41_TEST_CHUNK", "2048"))  # a multiple of the CP2 write grid (2048 tokens)
MAXSEQ = int(os.environ.get("V41_TEST_MAXSEQ", "65536"))


def _gold_from_blob(blob, cfg, S):
    """the blob as model.py's cache layout (cache.pt 'layers'), so test_v41_kv_export._expected lays it out the ring's way"""
    assert int(blob["hi"]) == S and int(blob["lo"]) == 0
    gold = {}
    for L in range(cfg.n_layers):
        w = torch.zeros(128, 512)
        for q in range(S - 128, S):
            w[q % 128] = blob["win"][L][q - (S - 128)].float()
        gold[L] = {"window_kv_cache": w[None]}
    for L in (2, 8, 14, 20):
        gold[L]["compress_kv_cache"] = blob[f"ent{L}"].float()[None]
        gold[L]["index_k_cache"] = blob[f"key{L}"].float()[None]
    return gold


@pytest.mark.parametrize("mesh_device, device_params", _MESH_CONFIGS, indirect=["mesh_device", "device_params"])
def test_ssport_export_through_the_table(mesh_device, device_params, tmp_path):
    cfg = V41Config.load(os.environ.get("PREFILL_HF_MODEL", "/mnt/tt-data/sdawle/models/DeepSeek-V4.1-Flash-1017"))
    meta = json.load(open(os.path.join(TRACE, "meta.json")))
    ids = [int(v) for v in open(meta["prompt_ids_file"]).read().replace("\n", ",").split(",") if v.strip()]
    rt = SsRemoteRuntime(mesh_device, cfg, chunk_size=CHUNK, max_seq_len=MAXSEQ, num_users=1)
    exp = allocate_v41_kv_export(mesh_device, cfg, max_seq_len=MAXSEQ, num_users=1, decoder=True)
    rt.compile(exp)

    def request(n):
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            word = 0 | MARKED_FLAG | (LAST_CHUNK_FLAG if end == n else 0)
            rt.prefill_chunk(ids[start:end], exp, slot_id=word, actual_start=start, actual_end=end)
        ttnn.synchronize_device(mesh_device)

    table = ttnn.experimental.disaggregation.import_from_protobuf_file(
        rt.build_kv_chunk_table(exp, str(tmp_path / "t.pb"))
    )
    with open(serialize_device_map(mesh_device, str(tmp_path / "dm.json"))) as f:
        device_map = {tuple(int(x) for x in k.split(":")): int(v) for k, v in json.load(f).items()}
    widths = {"swa_window": 512, "csa_unified": 512, "index_k": 128}

    def read_slot(n_tokens):
        out: dict = {}
        for g, L, pos, _t, _b, _row in table_rows(exp, cfg, slot=0, prompt_tokens=n_tokens):
            loc = table.lookup(L, pos, 0, GROUPS.index(g))
            uid = _resolve_unique_id(table.get_device_group(loc.device_group_index).fabric_node_ids, device_map)
            raw = ttnn.experimental.disaggregation.read_dram_umd(uid, loc.noc_addr, loc.size_bytes)
            out.setdefault((g, L), []).append(_decode_kv_chunk(bytes(raw), widths[g]).float())
        return {k: torch.cat(v, 0) for k, v in out.items()}

    def check(n, tag):
        blob = EngineClient(os.environ["SSPORT_REMOTE"]).prefill_rows(ids[:n], 0, n)
        want = _expected(_gold_from_blob(blob, cfg, n), cfg, n)
        via = read_slot(n)
        worst = 1.0
        for (g, L), ref in sorted(want.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            got = via[(g, L)][: ref.shape[0]]
            nz = ref.abs().sum(-1) > 0
            _, p = comp_pcc(ref[nz], got[nz])
            worst = min(worst, p)
            if L in (0, 2, 8, 14, 20, 21, 24, 39):
                logger.info(
                    f"[ssport export] {tag} {g:12s} layer {L:2d}: {int(nz.sum())}/{ref.shape[0]} rows PCC {p:.6f}"
                )
        logger.info(
            f"[ssport export] {tag}: worst PCC {worst:.6f}; runtime stats {rt.stats}; store {rt.store.bytes / 2**20:.0f} MiB"
        )
        assert worst >= 0.999, f"{tag}: worst export PCC {worst:.6f}"

    n1, n2 = (
        2560,
        4096,
    )  # the second request extends the first: its whole first block [0, 2048) comes from the host store
    assert len(ids) >= n2, len(ids)
    request(n1)
    check(n1, "first request")
    request(n2)
    check(n2, "returning request")
    assert rt.stats["stored_rows"] > 0, rt.stats
