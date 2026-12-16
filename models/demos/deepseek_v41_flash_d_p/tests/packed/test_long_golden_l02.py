# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GL.1 (OWNER 2026-12-16): layers 0-2 over a REAL long history against the full-precision CPU golden.

The golden (spec ladder rung ``s524288_l02``, made by results/GL.1_golden.sh; ``LG_RUNG`` picks another of the same
form, e.g. the smoke ``s16384_l02`` or a later 1M rung) holds layers 0, 1, 2 over the agentic_cc text (real tokens, never
repeated) in 8192-token chunks: the last chunk's layer outputs and every state at the end (window rings, layer 2's
compressed KV, index keys and top-k ids over every position). Layer 2 is the first KV / index source, so its block
top-k, the history sends (the gather engine) and the sparse attention over the whole history are the paths checked.

One request on the gate's shared load (GL.3, OV-151 / F283: one model load per gate: the spec's layers, the same
request as the determinism unit's, BATCH_SHARED), every chunk from 0 on the device (state.note_tokens,
begin_chunk(last=False) as DECODER_SKIP=decode serves a prefill, embed, model.layer over every held layer: the single
path the serving runtime takes; the layers past 2 just run, under decode 21-39 skipped and 20 its KV head only), the
device's own history (nothing loaded from the golden); only layers 0-2 are compared, then
    err_layer_L00..L02   rel L2 of the last chunk's layer outputs vs the golden (gated, each with <metric>_limit)
    err_state_<name>_L0i every state over every position (testing/ladder.check_states: float states rel L2, the top-k
                         ids by their missed fraction), each with its limit
every limit = calib x the official reference's drift on the same comparison (drift-<rung>.json; testing/e2e_limits,
F128 / F134 / F135), never a fixed bar.

The long-history paths must have run (asserted, recorded):
    LG_PATHS=forced (default)  the block top-k on every eligible indexer call (indexer.force_block_select(True)) and the
                     gather engine at every history (GATHER_ENGINE_ALWAYS=on): at 512k the shipped thresholds choose
                     neither on the single path until the very end (block top-k from 262144 keys = position 524288 at
                     layer 2's ratio 2; the engine from SINGLE_GATHER_ENGINE_MIN_HIST 917504), so the test forces them;
                     both are exact (the block top-k up to ties, the engine moves data), the golden judges them
    LG_PATHS=served  the gate's environment as is (at 1M the thresholds choose both: asserted where due)
Metrics: lg_block_topk_calls, lg_plain_topk_calls, lg_engine_chunks, lg_history_chunks, lg_paths_on (1 = every path
due ran), lg_prefill_seconds, lg_chunk_seconds_max, model_load_s.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "BRINGUP_CHUNK=8192 <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
         models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_golden_l02.py"
(the gate's one load: the spec's layers at the 8192 chunk; 64 chunks.)
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import time

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing import e2e_limits as E
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.common.bringup.testing.ladder import check_states, rel

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True
BATCH_ITEM_VARS = ("LG_RUNG", "LG_PATHS")
BATCH_MAX_SEQ = 524288  # the rung's history (core/batch.SEQ_MARK: one line)
RUNG = os.environ.get("LG_RUNG", "s524288_l02")
PATHS = os.environ.get("LG_PATHS", "forced")
LAYERS = [0, 1, 2]


def _mod(name: str):
    return importlib.import_module(f"models.demos.deepseek_v41_flash_d_p.tt.{name}")


@mesh_parametrize(timeout_s=7200)
def test_long_golden_l02(mesh_device, monkeypatch, request):
    if mesh_device is None:
        pytest.skip("device test")
    assert PATHS in ("forced", "served"), PATHS
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as PCM

    IX, SG = _mod("indexer"), _mod("single_gather")
    g = Golden.for_rung(S, RUNG)
    assert g.layers == LAYERS, f"golden {g.dir} holds layers {g.layers}, not {LAYERS}"
    assert g.manifest.get("text_name"), f"golden {g.dir}: not a long-text rung (no text_name)"
    seq, chunk, last = g.seq, g.chunk, g.n_chunks - 1
    assert int(S.data["target"]["chunk"]) == chunk, f"run with BRINGUP_CHUNK={chunk} (the golden's chunk)"
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import table_seq

    if table_seq(int(S.data["target"]["seq"]), chunk) < seq:  # (DS41-279: the load's tables reach the history)
        monkeypatch.setitem(S.data["target"], "seq", seq)
    # GL.3 (OV-151, F283): the gate's one load, the determinism unit's request (every spec layer; under
    # DECODER_SKIP=decode its executed layers), never a model of layers 0-2 of its own
    model = S.hooks().device_model(mesh_device, S, list(S.layers()), lm_head=False)
    held = list(getattr(model, "layers", S.layers()))
    assert set(LAYERS) <= set(held), f"the shared model holds layers {held}, not {LAYERS}"
    metrics.record("model_load_s", round(getattr(model, "load_seconds", 0.0), 1))
    assert getattr(model, "chunk", chunk) == chunk, f"the held model's chunk is {model.chunk}, not {chunk}"
    assert seq <= model.max_seq, f"the load's tables reach {model.max_seq} < {seq}"

    # the indexer calls' block top-k decisions and calls (DS41-311: the held indexers' module globals and sys.modules')
    ixs = [model.blocks[i].indexer for i in LAYERS if getattr(model.blocks[i], "indexer", None) is not None]
    assert ixs, "no indexer layer among layers 0-2"
    gl = list({id(d): d for d in [type(ixs[0]).block_topk.__globals__, vars(IX)]}.values())
    decisions, block = [], {"calls": 0}

    def _wrap(orig, glb):
        def use_block_select(ix, kv_len, t, packed=False):
            got = orig(ix, kv_len, t, packed=packed)
            if sys._getframe(1).f_code.co_filename.endswith(("packed_glued.py", "indexer.py")):
                elig = bool(
                    glb["block_select_on"]()
                    and getattr(ix, "bsel_ok", False)
                    and glb["bsel_blocks"](t) >= ix.topk
                    and glb["two_level_fits"](t, ix.topk)
                )
                due = elig and int(kv_len) >= glb["bsel_min"](packed)
                decisions.append(dict(got=bool(got), elig=elig, due=bool(due), kv=int(kv_len)))
            return got

        return use_block_select

    def _count(ix, logits, out, keys_vl):
        block["calls"] += 1

    for d in gl:
        monkeypatch.setitem(d, "use_block_select", _wrap(d["use_block_select"], d))
    # BSEL_CHECK is a one-slot list (tt/indexer.py): set in place, restored after (monkeypatch.setitem needs a dict)
    for chk in {id(d["BSEL_CHECK"]): d["BSEL_CHECK"] for d in gl}.values():
        request.addfinalizer(lambda chk=chk, old=chk[0]: chk.__setitem__(0, old))
        chk[0] = _count

    tokens = g.tokens()
    assert tokens.numel() == seq
    state = model.new_state(seq)
    if hasattr(model, "steady_state"):
        model.steady_state(None)
    trail, times = {}, []
    sg0 = int(SG.STATS.get("chunks", 0))
    with contextlib.ExitStack() as st:
        if PATHS == "forced":
            for d in gl:
                st.enter_context(d["force_block_select"](True))
            st.enter_context(PCM.switch("GATHER_ENGINE_ALWAYS", "on"))
        for c in range(g.n_chunks):
            s0, end = c * chunk, (c + 1) * chunk
            ids = tokens[s0:end].long()
            t0 = time.time()
            state.note_tokens(ids, s0, end)
            model.begin_chunk(ids, s0, last=False)
            h = model.embed(ids)
            for i in held:
                h2 = model.layer(i, h, s0, state, end)
                model.free(h)
                h = h2
                if c == last and i in LAYERS:
                    trail[i] = model.to_host(h).float()
            model.free(h)
            model.sync()
            times.append(time.time() - t0)
            if c % 8 == 0 or c == last:
                print(
                    f"chunk {c} [{s0}, {end}) {times[-1]:.2f} s; block top-k calls so far {block['calls']}", flush=True
                )
    engine = int(SG.STATS.get("chunks", 0)) - sg0
    metrics.record("lg_prefill_seconds", round(sum(times), 2))
    metrics.record("lg_chunk_seconds_max", round(max(times), 3))

    # ---- which long-history paths ran
    taken = sum(x["got"] for x in decisions)
    due = sum(x["due"] for x in decisions)
    why = []
    if PATHS == "forced":
        if not taken or any(x["elig"] and not x["got"] for x in decisions):
            why.append(f"the forced block top-k: {taken} of {len(decisions)} decisions took it: {decisions[:3]}")
        if engine < g.n_chunks - 1:  # (every chunk with a history; chunk 0 has none)
            why.append(f"the forced gather engine took {engine} of {g.n_chunks - 1} chunks with a history")
    else:
        if any(x["due"] and not x["got"] for x in decisions):
            why.append(f"the block top-k was due on {due} calls, taken on {taken}")
    if block["calls"] != taken:
        why.append(f"{block['calls']} block top-k calls, {taken} decisions took it")
    paths_on = int(not why)
    metrics.record("lg_block_topk_calls", block["calls"])
    metrics.record("lg_plain_topk_calls", len(decisions) - taken)
    metrics.record("lg_engine_chunks", engine)
    metrics.record("lg_history_chunks", g.n_chunks - 1)
    metrics.record("lg_paths_on", paths_on, why="; ".join(why)[:500])
    print(
        f"{RUNG} ({PATHS}): block top-k {block['calls']} calls ({taken} of {len(decisions)} decisions, due {due}); "
        f"gather engine {engine} of {g.n_chunks - 1} chunks; prefill {sum(times):.1f} s",
        flush=True,
    )

    # ---- vs the golden: the last chunk's layer outputs, every state over every position
    drift = E.load(g.dir, RUNG)
    failed = []
    for i in LAYERS:
        want = g.layer(last, i)["out"].float()
        e = rel(trail[i], want)
        metrics.record(f"pcc_layer_L{i:02d}", metrics.pcc(trail[i], want))
        metrics.record(f"err_layer_L{i:02d}", e)
        E.check(drift, f"layer_L{i:02d}", f"err_layer_L{i:02d}", e, failed)
        print(f"layer {i}: rel {e:.6f} (limit {E.err_limit(drift, f'layer_L{i:02d}'):.6f})", flush=True)
    check_states(state, g, LAYERS, seq, drift, failed, S.get("tests.waivers"))
    state.free()
    assert paths_on, "; ".join(why)
    assert not failed, "\n".join(failed)
