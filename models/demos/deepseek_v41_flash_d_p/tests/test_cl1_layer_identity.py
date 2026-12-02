# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CL.1 (OWNER 2026-12-01: cleanup, no behaviour change): the default path's layer outputs before and after the
cleanup, bit for bit, at layer level (no full-model load). TEST ONLY. The same file runs on both branches
(model_bringup / model_bringup_batching): it uses only the framework's model API and the packed harness
(tt/packed_device.run_chunk), never a module the cleanup deletes.

Layers: LAYERS (0..24: every block kind of spec.block_types - swa 0, swa_engram 1, enc_source 2, enc_reuse 3,
enc_source_engram 14, dec_candidate 20, dec_reuse 21, dec_reindex 24 - and every one a MoE layer), run on the gate's
one model (testing/batch.device_model of the spec's layers: one load per gate, spec tests.one_load; the workloads run
LAYERS only; the mesh the framework opened, FABRIC_2D_TORUS_XY / the spec's device_params). The batching baseline
was recorded on a LAYERS-only load: the same entries (each workload runs the layer list it is given).

Workloads (each run twice in the process, fresh states: cl1_layer_repeat_mismatch = entries whose hashes differ):
    single   one single-request chunk of BRINGUP_CHUNK rows at history PREFIX = 40960 (state.load_prefix from the
             s56320 golden, as tests/test_cross_branch.py: run_once), DECODER_SKIP off for the run (every layer of
             LAYERS computes): layer_Lxx (sha256 of model.to_host of every layer output), final_hidden, every served
             record the chunk wrote.
    packed   (only when the chunk is 8192 rows) one glued packed chunk of 4 x 2048 rows at long histories
             (starts PACKED_STARTS, each slot's history [0, start) loaded from the golden as above) with the packed gate's
             switches (PACKED_SWITCHES, call-time switches: bringup/hooks.batch_call_settings) under DECODER_SKIP=decode
             (the served mode): packed_Sk_Lxx (sha256 of segment k's rows of every computed layer output: streams and
             pre) and packed_Sk.<served config> (the slot's served records over [0, end)).
Routed-weight cache (CL.1 (A)(b)): every MoE layer's routed-weight files as the adapter resolves them (the first of
its candidates that exists): cl1_weight_cache_misses = MoE layers of LAYERS whose files the adapter does not find (a
load would rebuild them), + the adapter's own count of rebuilds in this process (ROUTED_CACHE_STATS, after CL.1); the
resolved files' names, sizes and sha256 of their first and last MiB are in the record (bytes compared before / after).
Op level: the one kept stock edit (moe_grouped_topk fp32_selection, kept for glm53_flash_d_p/tt/router.py) on glm53's
call (_topk_op_check: selection sets vs float64, determinism; cl1_topk_op_bad). No caller switched to main's
generic_op runs on the default or packed path (the switched callers are toy ops and a fork test), so none is run here.

Record: /scratch/$USER/bringup/deepseek_v41_flash_d_p/cl1/<branch>_<chunk>_<role>.json. CL1_ROLE=before writes the
baseline (labelled with the start commit; refused when one exists unless CL1_OVERWRITE=1); the default (after)
compares with it: cl1_layer_mismatch (entries whose hashes differ), cl1_layer_compared (entries both hold).

    PYTHONPATH=$PWD BRINGUP_CHUNK=8192 DS41_DECODER_SKIP=decode CL1_ROLE=before scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_cl1_layer_identity.py
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.positions import _free
from models.demos.deepseek_v41_flash_d_p.tests import cross_branch_common as X

S = spec()
BATCH_SHARED = True  # (the mesh and the model through the framework: testing/batch.device_model)
BATCH_ITEM_VARS = ("CL1_ROLE", "CL1_OVERWRITE")
REPO = Path(__file__).resolve().parents[4]
LAYERS = list(range(25))
PREFIX = X.PREFIX  # 40960
PACKED_CHUNK = 8192
PACKED_STARTS = (40960, 32768, 24576, 16384)  # 4 x 2048 rows: long histories, each its own slot
PACKED_SEG = 2048
PACKED_SWITCHES = {  # the packed gate's (test_packed_fast_tier / test_no_rebuild) call-time switches
    "PACKED": "on",
    "PACKED_MOE": "on",
    "PACKED_GATHER_HIDE": "on",
    "PACKED_ATTN_ONECALL": "on",
    "PACKED_HOST_FAST": "on",
    "PACKED_LANE_BALANCE": "on",
    "PACKED_LONG_HIDE": "on",
    "PACKED_GLUED": "on",
    "PACKED_GLUED_ONECALL": "on",
    "PACKED_GLUED_DYNAMIC": "on",
    "POS_DYNAMIC": "on",
}


def record_path(chunk: int, role: str) -> Path:
    root = Path(f"/scratch/{os.environ.get('USER', 'user')}/bringup/deepseek_v41_flash_d_p/cl1")
    branch = X.git_info(REPO)["branch"].replace("/", "_")
    return root / f"{branch}_{chunk}_{role}.json"


# ------------------------------------------------------------------------------------------------ routed weights
def _file_digest(p: Path) -> dict:
    """name, size and sha256 of the first and the last MiB (the files are GBs: the bytes are the same file's)."""
    n = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(1 << 20))
        if n > (1 << 20):
            f.seek(max(1 << 20, n - (1 << 20)))
            h.update(f.read(1 << 20))
    return {"name": p.name, "size": n, "sha256_ends": h.hexdigest()}


def _candidates(moe) -> list:
    """The adapter's candidate files of a MoE layer, in its order (CL.1: cache_candidates; before it: the block's own
    names, then the main block's when its plan lays the weights out the same)."""
    if hasattr(moe, "cache_candidates"):
        return [c for c in moe.cache_candidates() if c is not None]
    cands = list(moe._cache_paths(moe.lay) or [])
    main = moe._main_cache_paths(moe.block(), moe.lay)
    return cands + ([main] if main is not None else [])


def routed_cache(model) -> dict:
    """{layer: {"files": resolved file digests or None, "candidates": names}} of every MoE layer of the model."""
    out = {}
    for i in sorted(model.blocks):
        if i not in LAYERS:
            continue
        moe = getattr(model.blocks[i], "moe_block", None)
        if moe is None or not hasattr(moe, "lay"):
            continue
        cands = _candidates(moe)
        hit = next((c for c in cands if all(Path(p).exists() for p in c.values())), None)
        out[f"L{i:02d}"] = {
            "candidates": [{k: Path(p).name for k, p in c.items()} for c in cands],
            "files": None if hit is None else {k: _file_digest(Path(p)) for k, p in sorted(hit.items())},
        }
    return out


# ------------------------------------------------------------------------------------------------ workloads
def _single(model, g, tokens, chunk: int) -> dict:
    from models.demos.deepseek_v41_flash_d_p.tests import test_cross_branch as CB

    pre, _ = CB._golden_prefix(g, LAYERS, PREFIX)
    loaded = getattr(model, "skip_mode", "off")
    if loaded != "off":
        model.use_decoder_skip("off")
    try:
        return CB.run_once(model, LAYERS, tokens, chunk, PREFIX, pre)
    finally:
        if loaded != "off":
            model.use_decoder_skip(loaded)


def _packed(model, g, tokens) -> dict:
    """One glued 4 x 2048 chunk at long histories (module docstring) -> {entry: sha record}."""
    from models.demos.deepseek_v41_flash_d_p.tests import test_cross_branch as CB
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as PC
    from models.demos.deepseek_v41_flash_d_p.tt.packed import GluedChunk, Segment
    from models.demos.deepseek_v41_flash_d_p.tt.packed_device import run_chunk

    segs = tuple(Segment(k, p, p + PACKED_SEG) for k, p in enumerate(PACKED_STARTS))
    desc = GluedChunk(PACKED_CHUNK, segs)
    entries, states = {}, []
    loaded = getattr(model, "skip_mode", "off")
    if loaded != "decode":
        model.use_decoder_skip("decode")
    try:
        for s in segs:
            pre, _ = CB._golden_prefix(g, LAYERS, s.start)
            st = model.new_state(PREFIX + PACKED_CHUNK)
            states.append(st)
            for i in LAYERS:
                st.load_prefix(i, pre[i], s.start)
            if hasattr(st, "load_tokens"):
                st.load_tokens(tokens[: s.start])
            del pre
        ids = desc.pack_ids([tokens[s.start : s.end].long() for s in segs])

        def on_layer(i, h):
            if not hasattr(h, "streams"):
                return
            for k in range(len(segs)):
                n = desc.rows(k)
                if n > 0:
                    entries[f"packed_S{k}_L{int(i):02d}"] = X.sha(PC.boundary_rows(model, h, desc, k, n))

        with ExitStack() as es:
            for key, v in PACKED_SWITCHES.items():
                es.enter_context(PC.switch(key, v))
            S.hooks().batch_call_apply(model)  # (POS_DYNAMIC & co: refreshed in the load's snapshot)
            run_chunk(model, desc, ids, states, LAYERS, on_layer=on_layer)
            model.sync()
        S.hooks().batch_call_apply(model)
        for k, (s, st) in enumerate(zip(segs, states)):
            for i in LAYERS:
                for name, t in sorted(st.served(i, s.end).items()):
                    entries[f"packed_S{k}.L{i:02d}.{name}"] = X.sha(t)
        model.sync()
    finally:
        for st in states:
            _free(st)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
    return entries


def _topk_op_check(mesh_device) -> dict:
    """The one kept stock edit (moe_grouped_topk fp32_selection; glm53_flash_d_p/tt/router.py uses it, DS41's default
    and packed paths do not): glm53's call on random logits, both selection modes, each twice. Selection sets vs a
    float64 reference (sigmoid + bias, top k; rows whose k-th / k+1-th gap is below 1e-5 skipped), determinism."""
    import torch

    import ttnn

    op = ttnn.experimental.deepseek_prefill.moe_grouped_topk
    rows, E, k = 256, 256, 8
    gen = torch.Generator().manual_seed(1201)
    x = torch.randn(1, 1, rows, E, generator=gen) * 2.0
    bias = torch.randn(1, 1, 1, E, generator=gen) * 0.1
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
    tb = ttnn.from_torch(
        bias.expand(1, 1, rows, E).contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=rep,
    )
    s64 = torch.sigmoid(x.double()) + bias.double()
    top = torch.topk(s64, k + 1, dim=-1).values
    keep = (top[..., k - 1] - top[..., k]) > 1e-5
    ref = torch.topk(s64, k, dim=-1).indices.sort(-1).values
    out = {}
    for fp32 in (False, True):
        got = []
        for _ in range(2):
            wts, idx = op(
                tx,
                tb,
                n_groups=1,
                summed_experts_per_group=1,
                topk_groups=1,
                n_activated_experts=k,
                route_scale=1.0,
                epsilon=1e-20,
                stable_sort=True,
                fp32_selection=fp32,
            )
            got.append(ttnn.to_torch(ttnn.get_device_tensors(idx)[0]).to(torch.int64)[..., :k].sort(-1).values)
            ttnn.deallocate(wts)
            ttnn.deallocate(idx)
        mism = int(((got[0] != ref).any(-1) & keep).sum())
        out[f"fp32_selection={fp32}"] = {
            "rows": int(keep.sum()),
            "set_mismatch": mism,
            "repeat_equal": bool(torch.equal(got[0], got[1])),
        }
    ttnn.deallocate(tx)
    ttnn.deallocate(tb)
    return out


# ------------------------------------------------------------------------------------------------ the test
@mesh_parametrize(timeout_s=2 * 3600)
def test_cl1_layer_identity(mesh_device):
    chunk = int(S.get("target.chunk"))
    role = os.environ.get("CL1_ROLE", "after").strip() or "after"
    assert role in ("before", "after"), role
    g = Golden.for_rung(S, "last")
    tokens = g.tokens()
    assert PREFIX + chunk <= tokens.numel(), (PREFIX, chunk, tokens.numel())
    assert set(LAYERS) <= set(g.layers), f"golden {g.dir} lacks layers {sorted(set(LAYERS) - set(g.layers))}"

    # the gate's one model (spec tests.one_load: one load per gate, shared with test_cross_branch / test_determinism):
    # the spec's full layer list; the workloads run LAYERS only (run_once / run_chunk take the layer list, the final
    # norm after layer 24), so the entries are those of a LAYERS-only load (DECODER_SKIP=decode does not depend on the
    # decoder count; exact's last_rows would)
    full = S.layers()
    assert set(LAYERS) <= set(full), f"the spec runs {full}, the check needs {LAYERS}"
    model = batch.device_model(S, mesh_device, full, lm_head=False)
    assert getattr(model, "max_seq", PREFIX + chunk) >= PREFIX + chunk, (model.max_seq, PREFIX + chunk)

    # routed-weight cache (A)(b): resolved after the load (the load itself read them)
    t0 = time.time()
    cache = routed_cache(model)
    misses = sum(1 for v in cache.values() if v["files"] is None)
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as V2

        stats = dict(getattr(V2, "ROUTED_CACHE_STATS", {}) or {})
    except Exception:  # noqa: BLE001 (the adapter's counter exists after CL.1)
        stats = {}
    misses += int(stats.get("miss", 0))
    print(
        f"CL1: routed-weight cache: {len(cache)} MoE layers, {misses} misses, adapter stats {stats} ({time.time() - t0:.1f}s)"
    )
    for k, v in list(cache.items())[:2]:
        print(f"CL1:   {k}: {v['files']}")

    runs = []
    for rep in range(2):
        e = {}
        t0 = time.time()
        e.update(_single(model, g, tokens, chunk))
        t1 = time.time()
        if chunk == PACKED_CHUNK:
            e.update(_packed(model, g, tokens))
        print(f"CL1: run {rep}: {len(e)} entries (single {t1 - t0:.1f}s, packed {time.time() - t1:.1f}s)", flush=True)
        runs.append(e)
    a, b = runs
    rep = X.diff(a, b)
    metrics.record("cl1_layer_repeat_mismatch", len(rep))
    metrics.record("cl1_weight_cache_misses", misses)
    if rep:
        print(f"CL1 REPEAT MISMATCH: {len(rep)} of {len(a)}; first {rep[:8]}")

    try:  # the kept stock edit, op level (glm53's call); an error here must not lose the identity record
        topk = _topk_op_check(mesh_device)
        topk_bad = sum(v["set_mismatch"] for k, v in topk.items() if k.endswith("True")) + sum(
            not v["repeat_equal"] for v in topk.values()
        )
    except Exception as e:  # noqa: BLE001
        topk, topk_bad = {"error": repr(e)[:400]}, 1
    print(f"CL1 topk op check (moe_grouped_topk, glm53's call): {topk}")
    metrics.record("cl1_topk_op_bad", topk_bad)

    info = X.git_info(REPO)
    record = {
        "role": role,
        **info,
        "chunk": chunk,
        "prefix": PREFIX,
        "layers": LAYERS,
        "packed_starts": list(PACKED_STARTS) if chunk == PACKED_CHUNK else [],
        "mesh": list(tuple(mesh_device.shape)),
        "env": X.run_env(),
        "repeat_mismatch": rep,
        "routed_cache": cache,
        "routed_cache_stats": stats,
        "topk_op_check": topk,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "entries": a,
    }
    out = record_path(chunk, role)
    out.parent.mkdir(parents=True, exist_ok=True)
    if role == "before":
        assert not out.exists() or os.environ.get("CL1_OVERWRITE") == "1", f"{out} exists (CL1_OVERWRITE=1 replaces)"
        out.write_text(json.dumps(record, indent=1))
        print(
            f"CL1: baseline {out} ({len(a)} entries; {info['branch']} {info['head'][:12]} dirty_files={info.get('dirty_tracked_files')})"
        )
        metrics.record("cl1_layer_compared", len(a))
        metrics.record("cl1_layer_mismatch", 0)
    else:
        out.write_text(json.dumps(record, indent=1))
        base_p = record_path(chunk, "before")
        assert base_p.exists(), f"no baseline {base_p}: run with CL1_ROLE=before on the start commit first"
        base = json.loads(base_p.read_text())
        c = X.compare(a, base["entries"])
        metrics.record("cl1_layer_compared", c["compared"])
        metrics.record("cl1_layer_mismatch", c["mismatch"])
        bytes_diff = [
            k
            for k, v in base.get("routed_cache", {}).items()
            if v.get("files") is not None
            and cache.get(k, {}).get("files") is not None
            and {n: (f["size"], f["sha256_ends"]) for n, f in v["files"].items()}
            != {n: (f["size"], f["sha256_ends"]) for n, f in cache[k]["files"].items()}
        ]
        metrics.record("cl1_weight_cache_bytes_mismatch", len(bytes_diff))
        print(
            f"CL1 vs baseline {base_p.name} ({base.get('branch')} {str(base.get('head'))[:12]}): {c['mismatch']} of "
            f"{c['compared']} entries differ; first {c['first']}; differing {c['differing'][:12]}; only here "
            f"{c['only_here'][:6]}; only in the baseline {c['only_ref'][:6]}; routed-weight files with other bytes "
            f"{bytes_diff[:6]}"
        )
        assert not c["only_ref"], f"entries of the baseline missing here: {c['only_ref'][:6]}"
        assert not bytes_diff, f"routed-weight files with other bytes than the baseline's: {bytes_diff[:6]}"
    assert not rep, f"not deterministic: {len(rep)} entries differ between two runs (first {rep[0]})"
    assert misses == 0, f"routed-weight cache misses: {misses}"
    assert topk_bad == 0, f"moe_grouped_topk op check (kept fp32_selection edit): {topk}"
