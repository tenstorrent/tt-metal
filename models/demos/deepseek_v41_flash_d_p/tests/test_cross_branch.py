# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Cross-branch single-request record (OWNER 2026-11-30 Phase 1, MB.P1; PHASE1_PLAN.md step 2): ONE fixed
single-request chunk on the device, every layer output and every served cache record it writes hashed (sha256 of the
bytes), so model_bringup and model_bringup_batching can be compared bit for bit. TEST ONLY: no model or op change.
The same file runs on both branches unchanged: it uses only the framework's model API (testing/batch.device_model,
new_state / load_prefix / load_tokens, harness.begin_chunk, embed / layer / final_norm / to_host / free / sync, the
state's window snapshot and compressed-cache configs), never a batching-only module.

Workload (fixed):
    history  [0, PREFIX = 40960): 8 chunks of 5120 = 5 chunks of 8192, inside the s56320 golden (ladder rung ``last``,
             CROSS_RUNG overrides). Loaded with ``state.load_prefix`` from the golden: compressed KV, index keys, top-k and
             candidate rows are the golden's own [0, 40960). The golden snapshots its fixed-size state only at 51200
             (metadata state_snapshots), so the window ring is that snapshot's (same ring phase: 40960 % 128 ==
             51200 % 128 == 0) -- a fixed, deterministic stand-in, NOT the true window at 40960 (this record is a
             cross-branch identity check, not an accuracy check; the ladder's ``last`` rung is the accuracy check).
             Engram tails: ``state.load_tokens(golden ids [0, 40960))`` (the compressed ids of 40957..40959).
    chunk    [40960, 40960 + BRINGUP_CHUNK) of the golden's ids, all 40 layers, DECODER_SKIP off (the loaded model is
             switched to off for the run when it was loaded otherwise), shipped defaults for everything else.

Entries (insertion order = comparison order):
    layer_Lxx           model.to_host(layer xx's output): the packed residual / mHC streams + pre [S, 4H + 4], natural
                        row order, every chip (fp32 on the host)
    final_hidden        model.to_host(model.final_norm(h)) [S, H]
    Lxx.0_window_kv_snapshot   the served 128-row window snapshot of every chip (WINDOW_KV_KEEP=snapshot128), else
                        Lxx.0_window_kv: the chunk's served window rows
    Lxx.<config>        every compressed-cache config of a KV-source layer (compress_kv / index_k, r1 / r2: what
                        kv_contract serves), the chunk's rows [start / r, end / r)
    Lxx.engram_tail     every engram layer's tail after the chunk (not served; the host state the next chunk hashes with)

CROSS_SKIP=decode (CV.1, OWNER 2026-12-02: DECODER_SKIP=decode bit-checked; default off = the workload above): the
loaded model is run as DECODER_SKIP=decode (use_decoder_skip; put back after) and the workload is two chunks the serving
runtime hands under decode (every chunk not-last: layers 0-19 in full, layer 20 its KV / index head, 21-39 never), each on
a fresh state with the same golden prefix [0, PREFIX):
    cap      [PREFIX, PREFIX + BRINGUP_CHUNK), actual end PREFIX + BRINGUP_CHUNK - CAP_SHORT (40 rows short: decode's
             cap = end // KV_BLOCK_SIZE x KV_BLOCK_SIZE < end, so the 0_window_kv snapshot stops at the cap); the ids
             past the end are the golden's own (the harness has no pad id; an identity check, not an accuracy check)
    replay   [PREFIX - 128, PREFIX - 128 + BRINGUP_CHUNK), global_write_start PREFIX (a prefix hit: DeepSeek's Encoder SWA
             Bounded Replay of 128 rows: every window truncated at the start, no history row below PREFIX written);
             engram tails from the ids before the chunk's start
Entries are prefixed cap. / replay.: layer_Lxx of every layer that returns a tensor (0-19), and every served record
(layers 0-19's window snapshot, layer 20's untouched, every compressed config, the engram tails); no final_hidden
(no layer computes the chunk's last rows).

Record: /scratch/$USER/bringup/deepseek_v41_flash_d_p/cross_branch/<CROSS_LABEL>.json (branch, HEAD, chunk, prefix,
golden, env, settings, entries). The workload runs twice in the one process (fresh state each time):
cross_branch_repeat_mismatch_<chunk> = entries whose two hashes differ (== 0 gates). cross_branch_compared_<chunk> =
entries compared (the repeat; with CROSS_REF_LABEL=<label> the entries both records hold), and with a reference
cross_branch_mismatch_<chunk> (differing entries) and the first differing entry printed.

    PYTHONPATH=$PWD BRINGUP_CHUNK=5120 CROSS_LABEL=mb_p1_5120 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_cross_branch.py
    # the other branch, compared with this one's record:
    PYTHONPATH=$PWD BRINGUP_CHUNK=5120 CROSS_LABEL=pb_5120 CROSS_REF_LABEL=mb_p1_5120 scripts/run_safe_pytest.sh ...
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import begin_chunk, mesh_parametrize, spec
from models.demos.common.bringup.testing.positions import _free
from models.demos.deepseek_v41_flash_d_p.tests import cross_branch_common as X
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

S = spec()
BATCH_SHARED = True  # FIX.29: takes the model of a bring-up batch process (core/batch.shareable)
BATCH_ITEM_VARS = (
    "CROSS_LABEL",
    "CROSS_REF_LABEL",
    "CROSS_RUNG",
    "CROSS_SKIP",
)  # (per run: the model does not read them)
REPO = Path(__file__).resolve().parents[4]
CAP_SHORT = 40  # CROSS_SKIP=decode, the cap chunk: actual end this many rows before the chunk's end (cap < end)
REPLAY = 128  # CROSS_SKIP=decode, the replay chunk: rows of encoder replay before global_write_start


def _golden_prefix(g: Golden, layers: list[int], prefix: int) -> tuple[dict, int]:
    """{layer: the tensors load_prefix takes} and the snapshot position whose fixed-size state stands in (module
    docstring): the growing tensors are the golden's final ones (load_prefix keeps [0, prefix))."""
    snaps = sorted(int(p) for p in g.meta.get("state_snapshots", []))
    same = [p for p in snaps if p % 128 == prefix % 128 and p >= prefix]
    at = prefix if prefix in snaps else (same[0] if same else g.seq)
    return {i: g.state(i, at=at) for i in layers}, at


def _served(state, i: int, start: int, end: int) -> dict:
    """Layer i's served records the chunk wrote (module docstring), host tensors."""
    out = {}
    w = state.window[i]
    if getattr(w, "snap", None) is not None:
        out["0_window_kv_snapshot"] = torch.stack([s.reshape(s.shape[-2], s.shape[-1]) for s in w.snapshot_host()])
    else:
        out["0_window_kv"] = w.to_host(end)[start:end]
    comp = getattr(state, "compress", {}) or {}
    if i in comp:
        for name, t in sorted(comp[i].by_config().items()):
            r = int(t.ratio)
            out[name] = t.to_host(end)[start // r : end // r]
    tail = (getattr(state, "tail", {}) or {}).get(i)
    if tail is not None:
        out["engram_tail"] = tail.clone()
    return out


def run_once(model, layers, tokens, chunk: int, prefix: int, pre: dict) -> dict:
    """The workload on a fresh state -> {entry: sha record}."""
    entries, serv = {}, {}
    state = model.new_state(prefix + chunk)
    try:
        for i in layers:
            state.load_prefix(i, pre[i], prefix)
        if hasattr(state, "load_tokens"):
            state.load_tokens(tokens[:prefix])
        ids = tokens[prefix : prefix + chunk]
        begin_chunk(model, ids, prefix)
        h = model.embed(ids)
        for i in layers:
            h2 = model.layer(i, h, prefix, state)
            model.free(h)
            h = h2
            entries[f"layer_L{i:02d}"] = X.sha(model.to_host(h))
        hidden = model.final_norm(h)
        model.free(h)
        model.sync()
        entries["final_hidden"] = X.sha(model.to_host(hidden))
        model.free(hidden)
        for i in layers:
            for name, t in _served(state, i, prefix, prefix + chunk).items():
                serv[f"L{i:02d}.{name}"] = X.sha(t)
        model.sync()
    finally:
        _free(state)
    entries.update(serv)
    return entries


def _skipped(h) -> bool:
    """The model's Skipped marker (DECODER_SKIP: a layer that hands no tensor on); by name, no model import."""
    return type(h).__name__ == "Skipped"


def run_decode(model, layers, tokens, chunk: int, prefix: int, pre: dict) -> dict:
    """CROSS_SKIP=decode's workload (module docstring) on fresh states -> {entry: sha record}."""
    entries = {}
    work = (
        ("cap", prefix, prefix, prefix + chunk - CAP_SHORT),
        ("replay", prefix - REPLAY, prefix, prefix - REPLAY + chunk),
    )
    for tag, start, wstart, end in work:
        serv = {}
        state = model.new_state(prefix + chunk)
        try:
            for i in layers:
                state.load_prefix(i, pre[i], prefix)
            if hasattr(state, "load_tokens"):
                state.load_tokens(tokens[:start])
            ids = tokens[start : start + chunk]
            model.begin_chunk(ids, start, last=False, write_start=wstart)
            h = model.embed(ids)
            for i in layers:
                h2 = model.layer(i, h, start, state, end)
                model.free(h)
                h = h2
                if not _skipped(h):
                    entries[f"{tag}.layer_L{i:02d}"] = X.sha(model.to_host(h))
            model.free(h)
            model.sync()
            for i in layers:
                for name, t in _served(state, i, start, end).items():
                    serv[f"{tag}.L{i:02d}.{name}"] = X.sha(t)
            model.sync()
        finally:
            _free(state)
        entries.update(serv)
    return entries


@mesh_parametrize(timeout_s=2 * 3600)
def test_cross_branch(mesh_device):
    layers = S.layers()
    assert layers == list(range(S.num_layers)), f"needs every layer, the spec runs {layers}"
    chunk = int(S.get("target.chunk"))
    prefix = X.PREFIX
    assert prefix % chunk == 0, f"PREFIX {prefix} is not a whole number of {chunk}-token chunks"
    rung = os.environ.get("CROSS_RUNG", "last")
    g = Golden.for_rung(S, rung)
    tokens = g.tokens()
    assert prefix + chunk <= tokens.numel(), (prefix, chunk, tokens.numel())
    assert set(layers) <= set(g.layers), f"golden {g.dir} lacks layers {sorted(set(layers) - set(g.layers))}"
    label = os.environ.get("CROSS_LABEL") or f"{X.git_info(REPO)['branch'].replace('/', '_')}_{chunk}"
    ref_label = os.environ.get("CROSS_REF_LABEL", "").strip()
    mode = os.environ.get("CROSS_SKIP", "off").strip() or "off"
    assert mode in ("off", "decode"), f"CROSS_SKIP={mode}: off or decode"

    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    assert getattr(model, "max_seq", prefix + chunk) >= prefix + chunk, (model.max_seq, prefix + chunk)
    t0 = time.time()
    pre, snap_at = _golden_prefix(g, layers, prefix)
    print(
        f"CROSS: golden {g.dir}, prefix {prefix}, window stand-in from the snapshot at {snap_at} ({time.time() - t0:.1f}s)"
    )
    loaded_skip = getattr(model, "skip_mode", "off")
    if loaded_skip != mode:
        model.use_decoder_skip(mode)
    try:
        runs = []
        for k in range(2):
            t0 = time.time()
            if mode == "decode":
                runs.append(run_decode(model, layers, tokens, chunk, prefix, pre))
            else:
                runs.append(run_once(model, layers, tokens, chunk, prefix, pre))
            print(f"CROSS: run {k}: {len(runs[-1])} entries, {time.time() - t0:.1f}s", flush=True)
    finally:
        if loaded_skip != mode:
            model.use_decoder_skip(loaded_skip)
    a, b = runs
    rep = X.diff(a, b)
    metrics.record(f"cross_branch_repeat_mismatch_{chunk}", len(rep))
    metrics.record(f"cross_branch_entries_{chunk}", len(a))
    if rep:
        print(
            f"CROSS REPEAT MISMATCH: {len(rep)} of {len(a)} entries differ between the two runs; first {rep[0]}: {rep[:8]}"
        )

    info = X.git_info(REPO)
    record = {
        "label": label,
        **info,
        "chunk": chunk,
        "prefix": prefix,
        "layers": layers,
        "mesh": list(tuple(mesh_device.shape)),
        "golden": {"dir": str(g.dir), "rung": rung, "hash": g.pinned_hash(), "window_snapshot_at": snap_at},
        "decoder_skip_loaded": loaded_skip,
        "skip": mode,
        "env": X.run_env(),
        "settings": {k: str(v) for k, v in settings.all().items()},
        "repeat_mismatch": rep,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "entries": a,
    }
    out = X.write(label, record)
    print(
        f"CROSS: record {out} ({len(a)} entries; {info['branch']} {info['head'][:12]}, chunk {chunk}, prefix {prefix}, CROSS_SKIP {mode})"
    )

    if ref_label:
        ref = X.read(ref_label)
        c = X.compare(a, ref["entries"])
        metrics.record(f"cross_branch_compared_{chunk}", c["compared"])
        metrics.record(f"cross_branch_mismatch_{chunk}", c["mismatch"])
        print(
            f"CROSS vs {ref_label} ({ref.get('branch')} {str(ref.get('head'))[:12]}, chunk {ref.get('chunk')}, prefix "
            f"{ref.get('prefix')}): {c['mismatch']} of {c['compared']} entries differ; first differing: {c['first']}; "
            f"differing {c['differing'][:12]}; only here {c['only_here'][:6]}; only in the reference {c['only_ref'][:6]}"
        )
        assert ref.get("chunk") == chunk and ref.get("prefix") == prefix, "the reference ran another workload"
        assert ref.get("skip", "off") == mode, f"the reference ran CROSS_SKIP={ref.get('skip', 'off')}, this {mode}"
    else:
        metrics.record(f"cross_branch_compared_{chunk}", len(a))
    assert not rep, f"not deterministic: {len(rep)} entries differ between two runs (first {rep[0]})"
