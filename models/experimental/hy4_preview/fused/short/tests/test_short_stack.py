# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rung 4 (goal50/sp/NOTES.md): ONE prefill stack alone in a device session, in the serving form's switches (the tp32
layout in trace mode, the layers of HY4_PDM_SHARED on one copy of the experts with HY4_SHARED_TRIMS, the stack's MTP
level with HY4_PROMPT_ENTRIES=1), built for passes of HY4_SP_ROWS rows: 4096 = the long stack (the reference
session); 1024 / 2048 = the SHORT stack, whose caches are in the long stack's 128-token stripe all the same
(tt/prefill_bridge.py PrefillBridge(chunk=, cache_chunk=4096)).

    test_stack_alone   the stack built and captured (DRAM a chip, trace region, the capture's segments); a prompt
                       written by its passes (a first turn of HY4_SP_PROMPT tokens from 0, then a second turn that
                       restarts on the 512 grid below it and adds HY4_SP_DELTA); both caches read back to the host
                       in token order and saved, a file a stack (HY4_SP_OUT/rows_<rows>.pt); then the pass timed: a
                       full chunk and 32 tokens, behind 0 and behind HY4_SP_CTX of context (filled by full passes)
    test_rows_compare  CPU: the short stacks' files against the long stack's: every layer slot's latent rows and
                       index keys, row by row (tt/prefill_bridge.py row_report: no row may match a displaced row of
                       the other stack better than its own)

Never two stacks in one process here. The mock builds no stack: on the mock the device test only says so.
Lines start with HY4_SP.
"""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION, trace_region
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

ROWS = [int(v) for v in os.environ.get("HY4_SP_ROWS", "4096,1024,2048").split(",") if v]
MAX_SEQ = int(os.environ.get("HY4_SP_MAX_SEQ", "131072"))
PROMPT = int(os.environ.get("HY4_SP_PROMPT", "5000"))
DELTA = int(os.environ.get("HY4_SP_DELTA", "1400"))
GRID = int(os.environ.get("HY4_SP_GRID", "512"))  # (the second turn's restart grid; 32 = a cut off the SP slab)
CTX = int(os.environ.get("HY4_SP_CTX", "94208"))
REPS = int(os.environ.get("HY4_SP_REPS", "5"))
LAYOUT = os.environ.get("HY4_PD_PREFILL", "tp32")
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
MTP = os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1"
OUT = os.environ.get("HY4_SP_OUT", "generated/hy4_preview/logs/g50sp2_rows")
MOCK_BUILD = os.environ.get("HY4_SP_MOCK_BUILD", "0") == "1"  # (try the stack's build on the mock)

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def ms(values):
    return f"{1e3 * min(values):.1f} / {1e3 * statistics.median(values):.1f}"


class Pass:
    """One pass of a stack's trace, timed: the input's upload, the staging (the eager copies into the trace's
    persistent tensors; a short stack's re-stripe index among them), the replay with its one wait."""

    def __init__(self, bridge):
        self.bridge, self.rt, self.kv, self.mesh = bridge, bridge.runtime, bridge.kv_caches, bridge.mesh_device
        self.chunk, self.sp = bridge.chunk, bridge.runtime.config.sp_factor
        self.controller = self.rt._controller

    def __call__(self, ids, start, end):
        from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor

        assert start % 32 == 0 and 0 < end - start <= self.chunk, (start, end)
        padded = [int(v) for v in ids[start:end]] + [0] * (self.chunk - (end - start))
        t0 = time.perf_counter()
        tt_in = prepare_prefill_input_tensor(padded, self.mesh, self.sp, False, pb.MESH, 0, chunk_start=start)
        extra = {}
        if self.bridge.mtp_levels:
            extra = dict(mtp_tokens=self.bridge.lookahead(ids, start, end), provided_levels=self.bridge.mtp_levels)
        ttnn.synchronize_device(self.mesh)
        t1 = time.perf_counter()
        md = self.rt._meta_words_dev((0, start, end))
        seen = {}
        replay = self.controller.replay

        def timed(variant=None):
            ttnn.synchronize_device(self.mesh)
            seen["t"] = time.perf_counter()
            replay(variant)
            ttnn.synchronize_device(self.mesh)
            seen["end"] = time.perf_counter()

        self.controller.replay = timed
        try:
            self.rt.prefill_chunk(
                tt_in, self.kv, slot_id=0, actual_start=start, actual_end=end, metadata_msg=md, **extra
            )
            ttnn.synchronize_device(self.mesh)
        finally:
            self.controller.replay = replay
        t2 = time.perf_counter()
        ttnn.deallocate(md)
        return {"upload": t1 - t0, "stage": seen["t"] - t1, "replay": seen["end"] - seen["t"], "pass": t2 - t1}

    def write(self, ids, start, end):
        """Positions [start, end) by this stack's passes, in order."""
        out = []
        for s in range(start, end, self.chunk):
            out.append(self(ids, s, min(s + self.chunk, end)))
        return out


def prompt_ids(n):
    ids = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    return (ids * (n // len(ids) + 1))[:n]


@galaxy
@pytest.mark.timeout(0)
@pytest.mark.parametrize("rows", ROWS)
def test_stack_alone(mesh_device, rows):
    if is_mock() and not MOCK_BUILD:
        pytest.skip("the prefill stack does not run on the mock (HY4_SP_MOCK_BUILD=1 tries its build)")
    mesh, n = mesh_device, TD.LAYERS
    short = rows != pb.CHUNK
    label = (
        f"stack alone [{n} layers, {LAYOUT}, {rows} rows a pass"
        + (f", caches in the stripe of {pb.CHUNK}" if short else "")
        + f", {MAX_SEQ} positions, shared {SHARED or 'none'}, trims {os.environ.get('HY4_SHARED_TRIMS', '') or 'none'}"
        + (", the stack's MTP level" if MTP else "")
        + "]"
    )
    shared = None
    d0 = pb.dram(mesh)
    if SHARED:
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        shared = SharedLayers(mesh, SHARED)
        shared.register()
    d_shared = pb.dram(mesh)
    restore_mla = None
    if is_mock():
        # The mock cannot load a sub-device manager (the process dies in load_sub_device_manager): the stack's windows
        # (the top-k beside the KV gather, the next layer's row push beside the attention, the MoE's dispatch) run
        # their programs one after the other on the mock. Everything else of the warm pass compiles as on the board.
        import contextlib

        from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA

        restore_mla = ttMLA._sub_device_manager
        ttMLA._sub_device_manager = contextlib.contextmanager(lambda self, manager_id: (yield))
        os.environ["TT_SPARSE_MLA_OVERLAP_PROFILE"] = "off"  # (the top-k and the KV gather one after the other)
    bridge = pb.PrefillBridge(
        mesh,
        num_layers=n,
        num_users=1,
        max_seq_len=MAX_SEQ,
        use_trace=True,
        layout=LAYOUT,
        **({"mtp_levels": 1} if MTP else {}),
        **({"chunk": rows, "cache_chunk": pb.CHUNK} if short else {}),
        **({"overlap_dispatch": False} if is_mock() else {}),
    )
    try:
        t0 = time.perf_counter()
        bridge.build()
        d1 = pb.dram(mesh)
        if is_mock():
            rs = bridge.runtime.cache_restripe
            logger.info(
                f"HY4_SP {label}: built on the mock, its warm pass compiled (no sub-device windows)"
                + (
                    ""
                    if rs is None
                    else f"; re-stripe: an SP rank's {rs.slab} rows -> the cache's {rs.cache_slab}-row slab, block {rs.cache_block}, {rs.writes} index writes"
                )
            )
            return
        from models.experimental.hy4_preview.fused.kv_store.dram_peak import DramPeak

        with DramPeak(mesh) as peak:  # (what the capture takes at its worst, sampled: a lower bound)
            bridge.capture()
            ttnn.synchronize_device(mesh)
        d2 = pb.dram(mesh)
        c = bridge.runtime._controller
        kinds = {}
        for kind, _ in c._program:
            kinds[kind] = kinds.get(kind, 0) + 1
        rs = bridge.runtime.cache_restripe
        logger.info(
            f"HY4_SP {label}: built and captured in {time.perf_counter() - t0:.0f} s; DRAM a chip MB: before "
            f"{1e3 * d0['allocated_gb']:.0f}, the shared experts {1e3 * (d_shared['allocated_gb'] - d0['allocated_gb']):.0f}, the "
            f"stack built + {1e3 * (d1['allocated_gb'] - d_shared['allocated_gb']):.0f} (its two caches included), captured + "
            f"{1e3 * (d2['allocated_gb'] - d1['allocated_gb']):.0f} (the capture's temporaries took at least {peak.mb} MB a "
            f"chip at their worst, {peak.samples} samples of the allocator); trace region {trace_region(mesh)}, the capture "
            f"{c.trace_bytes()} B a chip in {c.num_segments} segments {kinds}"
            + (
                ""
                if rs is None
                else f"; re-stripe: an SP rank's {rs.slab} rows -> the cache's {rs.cache_slab}-row slab, block {rs.cache_block}"
            )
        )
        if is_mock():
            return
        run = Pass(bridge)
        # ---- the prompt: a first turn from 0, a second turn that restarts on the 512 grid below its end
        ids = prompt_ids(max(PROMPT + DELTA, CTX + 2 * pb.CHUNK))
        first = run.write(ids, 0, PROMPT)
        restart = (PROMPT - 1) // GRID * GRID  # (a finer grid never keeps the row decode would rewrite)
        total = PROMPT + DELTA
        second = run.write(ids, restart, total)
        bridge.lengths[0] = total
        host = bridge.read_host()
        saved = {
            "rows": rows,
            "layers": n,
            "tokens": total,
            "restart": restart,
            "passes": (len(first), len(second)),
            "cache_layers": bridge.cache_layers,
            "indexer_types": tuple(bridge.cache_indexer_types),
            "latent": [host.latent(0, layer, total).to(torch.bfloat16) for layer in range(bridge.cache_layers)],
            "index": {
                layer: host.index_key(0, layer, total).to(torch.bfloat16)
                for layer in range(bridge.cache_layers)
                if host.is_full(layer)
            },
        }
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, f"rows_{rows}.pt")
        torch.save(saved, path)
        finite = all(bool(torch.isfinite(t.float()).all()) for t in saved["latent"])
        logger.info(
            f"HY4_SP {label} PROMPT: positions [0, {PROMPT}) by {len(first)} passes, then [{restart}, {total}) by "
            f"{len(second)} passes (replay ms {[round(1e3 * p['replay'], 1) for p in first + second]}); both caches read back "
            f"in {host.seconds:.1f} s: {len(saved['latent'])} layer slots of latent rows (all finite: {finite}), index keys "
            f"of slots {sorted(saved['index'])}; saved to {path}"
        )
        assert finite
        # ---- the pass timed: behind 0 and behind CTX (the context by full passes of this stack)
        new = sorted({32, rows} | ({1024, 2048} if not short else set()))
        for ctx in (0, CTX):
            if ctx:
                fill = run.write(ids, 0, ctx)
                logger.info(
                    f"HY4_SP {label} FILL of [0, {ctx}) by {len(fill)} full passes: replay ms min / median "
                    f"{ms([p['replay'] for p in fill])}, first {1e3 * fill[0]['replay']:.1f}, last {1e3 * fill[-1]['replay']:.1f}"
                )
            for tokens in new:
                got = [run(ids, ctx, ctx + tokens) for _ in range(REPS)]
                logger.info(
                    f"HY4_SP {label} CTX {ctx} NEW {tokens}: pass min / median ms {ms([g['pass'] for g in got])} "
                    f"(replay {ms([g['replay'] for g in got])}, staging {ms([g['stage'] for g in got])}, the input's "
                    f"upload {ms([g['upload'] for g in got])})"
                )
    finally:
        if restore_mla is not None:
            from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA

            ttMLA._sub_device_manager = restore_mla
            os.environ.pop("TT_SPARSE_MLA_OVERLAP_PROFILE", None)
        bridge.close()
        if shared is not None:
            shared.close()


@galaxy
@pytest.mark.timeout(0)
def test_latent_norm_eps_on_the_mock(mesh_device):
    """The latent norms' eps at the OP, not in the config: one stack (HY4_DM_LAYERS layers, the tp32 layout in trace
    mode) built on the mock with ttnn.rms_norm and ttnn.experimental.dit_fused_distributed_rmsnorm spied; every call
    whose weight is a q_a / kv_a layernorm weight of the stack's attention modules must carry the checkpoint's eps
    (checkpoint.py's latent_eps), and both the kv_a norm and a q_a norm must have been called."""
    if not is_mock():
        pytest.skip("the mock's test (no pass runs; the build's warm pass calls every latent norm)")
    import contextlib

    from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
    from models.experimental.hy4_preview.checkpoint import checkpoint_or_none

    ck = checkpoint_or_none()
    if ck is None:
        pytest.skip("no checkpoint (HY4_HF_MODEL)")
    modules, calls = [], []
    real_init, real_rms = ttMLA.__init__, ttnn.rms_norm
    real_dist = ttnn.experimental.dit_fused_distributed_rmsnorm

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        modules.append(self)

    def rms(*args, **kwargs):
        calls.append(("rms_norm", kwargs.get("weight"), kwargs.get("epsilon")))
        return real_rms(*args, **kwargs)

    def dist(*args, **kwargs):
        calls.append(("dit_fused_distributed_rmsnorm", kwargs.get("weight"), kwargs.get("epsilon")))
        return real_dist(*args, **kwargs)

    keep_sdm = ttMLA._sub_device_manager
    ttMLA._sub_device_manager = contextlib.contextmanager(lambda self, manager_id: (yield))
    os.environ["TT_SPARSE_MLA_OVERLAP_PROFILE"] = "off"
    ttMLA.__init__, ttnn.rms_norm, ttnn.experimental.dit_fused_distributed_rmsnorm = init, rms, dist
    bridge = None
    try:
        bridge = pb.PrefillBridge(
            mesh_device,
            num_layers=TD.LAYERS,
            num_users=1,
            max_seq_len=MAX_SEQ,
            use_trace=True,
            layout=LAYOUT,
            overlap_dispatch=False,
        )
        bridge.build()
        names = {
            "q_a_layernorm_weight": "q_a",
            "_q_a_norm_weight_tp": "q_a (TP slice)",
            "kv_a_layernorm_weight": "kv_a",
        }
        latent = {}
        for m in modules:
            for attr, name in names.items():
                w = getattr(m, attr, None)
                if w is not None:
                    latent[id(w)] = name
        seen = [(op, latent[id(w)], eps) for op, w, eps in calls if w is not None and id(w) in latent]
        wrong = [s for s in seen if s[2] is None or float(s[2]) != float(ck.latent_eps)]
        kinds = sorted({(op, name) for op, name, _ in seen})
        logger.info(
            f"HY4_SP latent norms at the op [{TD.LAYERS} layers, {ck.name}]: {len(modules)} attention modules, "
            f"{len(seen)} latent-norm calls of {len(calls)} norm calls {kinds}, eps {sorted({s[2] for s in seen})}, "
            f"the checkpoint's {ck.latent_eps}"
        )
        assert modules and seen, f"no latent norm was called ({len(modules)} attention modules, {len(calls)} norms)"
        assert not wrong, f"latent norms called with another eps than {ck.name}'s {ck.latent_eps}: {wrong[:6]}"
        assert any(n.startswith("kv_a") for _, n in kinds) and any(n.startswith("q_a") for _, n in kinds), kinds
    finally:
        ttMLA.__init__, ttnn.rms_norm, ttnn.experimental.dit_fused_distributed_rmsnorm = real_init, real_rms, real_dist
        ttMLA._sub_device_manager = keep_sdm
        os.environ.pop("TT_SPARSE_MLA_OVERLAP_PROFILE", None)
        if bridge is not None:
            bridge.close()


def test_rows_compare():
    """The short stacks' cache rows against the long stack's, of the same prompt (files of test_stack_alone)."""
    ref_path = os.path.join(OUT, f"rows_{pb.CHUNK}.pt")
    if not os.path.exists(ref_path):
        pytest.skip(f"{ref_path}: the long stack's session has not run")
    ref = torch.load(ref_path)
    compared = 0
    for rows in (1024, 2048):
        path = os.path.join(OUT, f"rows_{rows}.pt")
        if not os.path.exists(path):
            continue
        got = torch.load(path)
        assert (got["layers"], got["tokens"], got["cache_layers"], got["indexer_types"]) == (
            ref["layers"],
            ref["tokens"],
            ref["cache_layers"],
            ref["indexer_types"],
        ), "the two sessions wrote other prompts or other stacks"
        n, bad = got["tokens"], []
        for layer in range(got["cache_layers"]):
            for kind, a, b in (
                ("latent", ref["latent"][layer], got["latent"][layer]),
                ("index keys", ref["index"].get(layer), got["index"].get(layer)),
            ):
                if a is None:
                    continue
                a, b = a.float()[: n - 1], b.float()[: n - 1]  # (row n - 1 is the hand-over's, never read)
                r = pb.row_report(a, b)
                equal = float((a == b).all(dim=-1).float().mean())
                worst = float((a - b).abs().max())
                name = f"slot {layer}" + (" (the MTP level)" if layer >= got["layers"] else "")
                logger.info(
                    f"HY4_SP rows of the {rows}-row stack against the long stack's, {name} {kind}: {pb.format_report(r)}; "
                    f"rows equal in every value {100 * equal:.1f} %, largest difference {worst:.4f}"
                )
                if r["misplaced"] or r["min_row"] < 0.98:
                    bad.append((layer, kind, r["misplaced"], round(r["min_row"], 4)))
        assert not bad, f"{rows}-row stack: rows that are not the long stack's rows: {bad}"
        compared += 1
    if not compared:
        pytest.skip("no short stack's session has run")
