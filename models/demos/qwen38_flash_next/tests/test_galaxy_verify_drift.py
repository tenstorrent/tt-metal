# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where a verify pass's input-0 rows first differ from a plain decode step's on the real checkpoint (diagnostic,
Galaxy (8, 4), eager). Prepared 2026-11-27, NOT run yet.

On the e2e bench (perf/bench_spec.py, real checkpoint, ISL 1024, OSL 64, k = 3, MTP drafts) 26 of 32 users produce
exactly the plain greedy output and 6 diverge at near-ties. The MoE is bitwise between the verify and plain shapes
(test_galaxy_moe_verify_rows.py) and the attention block / GDN verify paths are bitwise on random-weight stacks
(test_galaxy_attention_verify_slots.py, test_galaxy_gdn_verify.py), so the difference is elsewhere: the HC / norms /
matmuls with more rows per call, the LM head on (k + 1) * cols rows, the PLE rows, the attention at real weights and
1K context, the GDN projections at more rows, the CCL sizes, or the verify step's inputs themselves.

test_verify_drift_real_checkpoint[n_layers]: the first n_layers of the real checkpoint (512 experts), the verify-row
paths on (GDN prefix scan, attention P4, PLE rows; slots for k = 3), a prefill of the bench's prompts (32 users, ISL
1024, perf/bench.py long_text_tokens), then ONE step run twice, layer by layer:
  plain    a decode pass of each user's greedy token after the prefill (decode_inputs, _decode_pass), QSA width of p;
  verify   a k = 3 verify pass (verify_inputs, verify_device_sets, VerifyPass) whose input 0 is that same token and
           whose drafts are that token repeated (arbitrary: only input 0's rows are compared). Two QSA widths:
           width=trace (every input at the width of p + k, as the bench's verify traces, tt/spec_trace.py) and
           width=own (each input at its own position's width; input 0 then has the plain step's width).
State: per layer, the layer's state the step changes (GDN recurrent state, conv window, carry; the QSA block sum; the
PLE conv history) is cloned before the plain forward, put back before the verify forward and put back again after it,
so both passes start every layer from the prefill state and the model is back at it for the next width. KV rows,
pooled QSA blocks and the prefix-slot ahead tensors are not restored: each pass writes the ones it reads first (a
decode writes its own row / closes its own block before scoring; verify P4 stores every block it closes before any
row is scored), and a later step rewrites them before any read. The selection stays sel = 0 (no commit). The host
n-gram contexts are restored after building each pass's inputs.

Compared bitwise per chip, input 0's rows only (verify rows are token-major: row t * cols + c is user c's input t):
  layer=-1 part=embed                   the embedded residual;
  per layer, in forward order:
  part=ple          the PLE term (PLE layers);
  part=hc_pre       the mixer's input (attn_hc.forward_pre);
  part=mixer        the GDN / attention block's output;
  part=moe_in       the MoE input (mlp HC pre, or the fused boundary's);
  part=moe          the MoE output;
  part=residual     the layer's output residual;
  part=state:<name> the layer's state after the pass (plain's live state vs verify's live slot = after input 0);
  part=kv<h>        attention layers: the KV row each user wrote at its position p;
  then the final logits of input 0, the greedy ids, and the LM head alone on plain's final residual repeated k + 1
  times (part=lm_head_rows: the LM head / greedy at verify row counts with identical inputs).
Prints `DRIFT width=.. layer=<i> kind=<gdn|attention|..> part=<..> bitwise=<bool> differing=<n>/<total>
max_abs=<x> users=<n>/<32>` lines, the greedy mismatches and `DRIFT width=.. first_difference: layer .. part ..`.
Asserts nothing about bitwise equality (a diagnostic): it fails only when the run itself breaks.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_verify_drift.py -s | grep DRIFT
"""

import os
from collections.abc import Mapping

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_attention import verify_attention_rows
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.slots import VerifyInputs
from models.demos.qwen38_flash_next.tt.spec_verify import VerifyPass, ple_contexts

K = 3  # drafts per verify step, as the bench's
WIDTH_MODES = ("trace", "own")


# ------------------------------------------------------------------------------------------ host comparison helpers
def _host(t):
    """Per-chip host copies of a device tensor, stacked: [chips, *per-chip shape] (fp8 widened to bf16 first)."""
    wide = ttnn.typecast(t, ttnn.bfloat16) if t.dtype == ttnn.fp8_e4m3 else t
    try:
        return torch.stack([ttnn.to_torch(d) for d in ttnn.get_device_tensors(wide)])
    finally:
        if wide is not t:
            ttnn.deallocate(wide)


def _input0(x, cols):
    """Input 0's rows (the first cols rows of dim -2) of a [chips, ..., R, W] host stack."""
    return x[..., :cols, :]


_INT_VIEW = {2: torch.int16, 4: torch.int32, 8: torch.int64, 1: torch.int8}


def _differ_mask(a, b):
    """Elementwise 'not bit for bit equal' (NaNs with the same bits are equal)."""
    if a.dtype.is_floating_point and a.dtype == b.dtype:
        view = _INT_VIEW[a.element_size()]
        return a.contiguous().view(view) != b.contiguous().view(view)
    return a != b


def compare(a, b, user_rows=None):
    """a, b host stacks -> dict(bitwise, differing, total, max_abs, users). user_rows: (rows, cols) when dim -2 of each
    chip's tensor holds the cols users of its mesh row (users counts the users (mesh row, column) with any differing
    element on any chip of their row), else users is None."""
    if tuple(a.shape) != tuple(b.shape):
        return dict(bitwise=False, differing=-1, total=max(a.numel(), b.numel()), max_abs=float("nan"), users=None)
    mask = _differ_mask(a, b)
    n = int(mask.sum())
    max_abs = 0.0
    if n:
        diff = (a.double() - b.double()).abs()
        diff = diff[~torch.isnan(diff)]
        max_abs = float(diff.max()) if diff.numel() else float("nan")
    users = None
    if user_rows is not None and mask.dim() >= 3 and mask.shape[-2] >= user_rows[1]:
        rows, cols = user_rows
        chips = mask.shape[0]
        r_dim = mask.shape[-2]
        per_row = mask.reshape(chips, -1, r_dim, mask.shape[-1]).any(dim=-1).any(dim=1)  # [chips, R]
        per_row = per_row[:, :cols].reshape(rows, cols, cols).any(dim=1)  # [mesh rows, users]: any chip of the row
        users = int(per_row.sum())
    return dict(bitwise=n == 0, differing=n, total=mask.numel(), max_abs=max_abs, users=users)


class DriftLog:
    """The DRIFT lines of one width mode and its first difference (forward order)."""

    def __init__(self, width_mode, users):
        self.width_mode, self.users = width_mode, users
        self.first = None
        self.rows = []

    def add(self, layer, kind, part, result):
        users = "-" if result["users"] is None else f"{result['users']}/{self.users}"
        print(
            f"DRIFT width={self.width_mode} layer={layer} kind={kind} part={part} bitwise={result['bitwise']} "
            f"differing={result['differing']}/{result['total']} max_abs={result['max_abs']:.6g} users={users}",
            flush=True,
        )
        self.rows.append((layer, kind, part, result))
        if not result["bitwise"] and self.first is None:
            self.first = (layer, kind, part, result)

    def summary(self):
        if self.first is None:
            print(f"DRIFT width={self.width_mode} first_difference: none (every compared part bitwise)", flush=True)
            return
        layer, kind, part, r = self.first
        print(
            f"DRIFT width={self.width_mode} first_difference: layer {layer} kind {kind} part {part} "
            f"(differing {r['differing']}/{r['total']}, max_abs {r['max_abs']:.6g})",
            flush=True,
        )


# ------------------------------------------------------------------------------------------ model setup
def _load(mesh_device, n_layers):
    """The first n_layers of the real checkpoint after a prefill of the bench's prompts (as
    test_galaxy_verify_layer_costs._real_checkpoint), the verify-row paths on with slots for K drafts
    (_enable_verify_rows) -> (model, gen, first: greedy ids after the prefill per user [users])."""
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.perf import bench
    from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import (
        REAL_ISL,
        REAL_MAX_SEQ_LEN,
        _enable_verify_rows,
    )
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    # QWEN38_DRIFT_ISL (default the bench's 1024): a long prompt puts the decode positions past ~2050 tokens, the QSA
    # sparse regime, where the plain decode's query position (from its pack) and the verify pass's (uploaded) must
    # still agree bit for bit (the decode's was truncated past 2^11 until 2026-11-27). max_seq_len: the smallest power
    # of two above the prompt and the test's steps.
    isl = int(os.environ.get("QWEN38_DRIFT_ISL", REAL_ISL))
    max_seq_len = REAL_MAX_SEQ_LEN
    while max_seq_len < isl + 64:
        max_seq_len *= 2
    gen = Qwen38FlashNextGenerator.from_pretrained(mesh_device, n_layers=n_layers, max_seq_len=max_seq_len)
    model = gen.model
    tokenizer = AutoTokenizer.from_pretrained(model.args.CKPT_DIR)
    ids = bench.long_text_tokens(tokenizer, model.rows * model.cols, isl)
    logits = gen.prefill_forward([row for row in ids])
    first = logits.float().argmax(dim=-1)
    _enable_verify_rows(model, K)
    return model, gen, first


def _layer_state(layer):
    """The layer's state a decode / verify step changes and the next read of the same position needs back:
    [(name, live tensor)]. The prefix-slot ahead tensors, KV rows and pooled blocks are left out (module docstring)."""
    att = layer.attention
    out = []
    if layer.is_linear:
        out.append(("gdn recurrent", att._row_rec))
        out += [(f"gdn conv {j}", w) for j, w in enumerate(att._row_conv)]
        if getattr(att, "_row_carry", None) is not None:
            out.append(("gdn carry", att._row_carry))
    else:
        out.append(("qsa block sum", att.indexer._acc))
    if layer.ple is not None:
        out.append(("ple history", layer.ple_history))
    return out


def _restore_contexts(model, contexts):
    for (i, c), ctx in contexts.items():
        model.layers[i].ple_states[c].token_context = ctx.clone()


def _kv_rows(layer, positions):
    """Each chip's KV row at its user's position (attention layers): [(head, host [chips, 2 * HD])]."""
    lo, hi = int(positions.min()), int(positions.max()) + 1
    flat = positions.reshape(-1)  # chip r * cols + c holds slot (r, c)
    out = []
    for h, cache in enumerate(layer.attention.kv_caches):
        rows = cache.rows
        part = ttnn.slice(rows, (0, 0, lo, 0), (1, 1, hi, rows.shape[-1]))
        try:
            host = _host(part)  # [chips, 1, 1, hi - lo, 2 * HD]
        finally:
            ttnn.deallocate(part)
        out.append((h, torch.stack([host[d, 0, 0, int(flat[d]) - lo] for d in range(host.shape[0])])))
    return out


class _Capture:
    """Instance-level wrappers on one layer that copy the parts of its forward to the host as they are produced (the
    real forward runs unchanged): ple, hc_pre, mixer, moe_in, moe."""

    def __init__(self, layer):
        self.layer = layer
        self.parts = {}
        self._patched = []

    def _wrap(self, obj, name, record):
        orig = getattr(obj, name)

        def wrapper(*args, **kwargs):
            out = orig(*args, **kwargs)
            record(args, out)
            return out

        setattr(obj, name, wrapper)
        self._patched.append((obj, name))

    def __enter__(self):
        layer, parts = self.layer, self.parts
        if layer.ple is not None:
            self._wrap(layer, "_ple_slots", lambda a, out: parts.__setitem__("ple", _host(out)))
        self._wrap(layer.attn_hc, "forward_pre", lambda a, out: parts.__setitem__("hc_pre", _host(out[0])))
        self._wrap(layer, "_attend_slots", lambda a, out: parts.__setitem__("mixer", _host(out)))

        def moe(a, out):
            parts["moe_in"] = _host(a[0])
            parts["moe"] = _host(out)

        self._wrap(layer.moe, "forward", moe)
        return self

    def __exit__(self, *exc):
        for obj, name in self._patched:
            obj.__dict__.pop(name, None)  # back to the class method
        self._patched = []
        return False


PARTS = ("ple", "hc_pre", "mixer", "moe_in", "moe")


# ------------------------------------------------------------------------------------------ the drift run
def _passes(model, gen, first, width_mode, owned):
    """The plain decode pass and the k = K verify pass of one step (input 0 = each user's greedy token after the
    prefill, drafts the same token) -> (plain SlotPass, VerifyPass, decode inputs, verify inputs, widths)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _grid

    n = K + 1
    users = len(gen.slots)
    tokens = _grid(model, gen, first, 0)  # [rows, cols]
    active = _grid(model, gen, torch.ones(users, dtype=torch.bool), False, torch.bool)
    contexts = ple_contexts(model)
    plain_width = model.decode_width(active)
    dec_in = model.decode_inputs(tokens, active, width=plain_width)
    _restore_contexts(model, contexts)
    plain = model._decode_pass(dec_in, owned)

    start = model.slots.position
    verify_width = model.decode_width(active, torch.where(active, start + K, start)) if width_mode == "trace" else None
    vin = VerifyInputs(n)
    model.verify_inputs(tokens[..., None].expand(*tokens.shape, n).contiguous(), active, vin, width=verify_width)
    _restore_contexts(model, contexts)
    steps = [model._decode_pass(s, owned) for s in model.verify_device_sets(vin, owned)]
    ids = torch.stack([s.ids.reshape(model.rows, -1) for s in steps], dim=1).reshape(model.rows, -1)
    vpass = VerifyPass(steps, ids, ids_device=model._verify_ids(steps))
    vpass.ple_rows = getattr(vin, "ngram_stacked", None)  # the chip rows' stacked n-gram rows, as _verify_pass
    if vpass.ids_device is not None:
        owned.append(vpass.ids_device)
    if any(layer.attention_scan_ready for layer in model.layers if not layer.is_linear):  # P4, as _verify_pass
        vpass.attention_rows = verify_attention_rows(steps, owned, model.args.max_seq_len)
    widths = (plain_width, [v.width for v in vin.sets])
    return plain, vpass, dec_in, vin, widths


def _compare_inputs(log, plain, step0, rows, cols):
    """The unpacked inputs of the plain step vs verify input 0 (cos / sin / KV rows / QSA / n-gram / keep tensors)."""

    def tensors(obj, prefix):
        if obj is None:
            return {}
        if isinstance(obj, ttnn.Tensor):
            return {prefix: obj}
        if isinstance(obj, Mapping):  # a dict, or a verify set's lazily sliced n-gram rows (model.VerifySetRows)
            out = {}
            for key, v in obj.items():
                out.update(tensors(v, f"{prefix}.{key}"))
            return out
        fields = getattr(obj, "tensors", None)
        if isinstance(fields, dict):
            return tensors(fields, prefix)
        if hasattr(obj, "__dict__"):
            return {f"{prefix}.{key}": v for key, v in vars(obj).items() if isinstance(v, ttnn.Tensor)}
        return {}

    for field in ("ids_device", "cos", "sin", "rows", "qsa", "ngram", "keep"):
        a, b = tensors(getattr(plain, field), field), tensors(getattr(step0, field), field)
        for name in sorted(set(a) | set(b)):
            if name not in a or name not in b:
                print(f"DRIFT_INPUT {name}: only in {'plain' if name in a else 'verify input 0'}", flush=True)
                continue
            log.add(-1, "inputs", f"input:{name}", compare(_host(a[name]), _host(b[name])))


def _run_layer(layer, h, step):
    """One layer's real forward with its parts captured -> (output residual, {part: host stack})."""
    with _Capture(layer) as cap:
        out = layer.forward(h, mode=step.mode, slots=step)
    return out, cap.parts


def _drift(mesh_device, model, gen, first, width_mode):
    from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import layer_kind

    rows, cols = model.rows, model.cols
    users = rows * cols
    log = DriftLog(width_mode, users)
    owned = []
    model.settle_gdn_slots()
    assert model.gdn_selection is None or not model.gdn_selection.pending, "start from the live slots (sel = 0)"
    plain, vpass, dec_in, vin, widths = _passes(model, gen, first, width_mode, owned)
    print(f"DRIFT width={width_mode} QSA widths: plain {widths[0]}, verify inputs {widths[1]}", flush=True)
    positions = model.slots.position.clone()
    h_p = h_v = None
    try:
        _compare_inputs(log, plain, vpass.steps[0], rows, cols)
        h_p = model._embed(plain.ids.reshape(rows, -1), ids=plain.ids_device)
        h_v = model._embed(vpass.ids.reshape(rows, -1), ids=vpass.ids_device)
        log.add(-1, "embed", "embed", compare(_host(h_p), _input0(_host(h_v), cols), (rows, cols)))

        for layer in model.layers:
            i, kind = layer.layer_idx, layer_kind(layer)
            state = _layer_state(layer)
            saved = [ttnn.clone(t) for _, t in state]
            try:
                out_p, parts_p = _run_layer(layer, h_p, plain)
                state_p = {name: _host(t) for name, t in state}
                kv_p = _kv_rows(layer, positions) if not layer.is_linear else []
                for (_, t), s in zip(state, saved):
                    ttnn.copy(s, t)
                out_v, parts_v = _run_layer(layer, h_v, vpass)
                state_v = {name: _host(t) for name, t in state}
                kv_v = _kv_rows(layer, positions) if not layer.is_linear else []
                for (_, t), s in zip(state, saved):  # back to the prefill state (the next width starts there)
                    ttnn.copy(s, t)
            finally:
                for s in saved:
                    ttnn.deallocate(s)
            for part in PARTS:
                if part in parts_p or part in parts_v:
                    a, b = parts_p.get(part), parts_v.get(part)
                    if a is None or b is None:
                        print(f"DRIFT width={width_mode} layer={i} part={part}: captured in one pass only", flush=True)
                        continue
                    log.add(i, kind, part, compare(a, _input0(b, cols), (rows, cols)))
            ttnn.deallocate(h_p)
            ttnn.deallocate(h_v)
            h_p, h_v = out_p, out_v
            log.add(i, kind, "residual", compare(_host(h_p), _input0(_host(h_v), cols), (rows, cols)))
            for name in state_p:
                log.add(i, kind, f"state:{name}", compare(state_p[name], state_v[name]))
            for (head, a), (_, b) in zip(kv_p, kv_v):
                log.add(i, kind, f"kv{head}", compare(a, b))

        _compare_head(mesh_device, model, log, h_p, h_v, rows, cols)
    finally:
        for t in (h_p, h_v):
            if t is not None:
                ttnn.deallocate(t)
        for t in owned:
            ttnn.deallocate(t)
        vpass.free_snapshots()
        dec_in.free()
        vin.free()
    log.summary()
    return log


def _compare_head(mesh_device, model, log, h_p, h_v, rows, cols):
    """Final logits and greedy ids of input 0 vs the plain step's, and the LM head alone at verify row counts on
    plain's final residual (repeated K + 1 times: each block of cols rows against plain's logits)."""
    n = K + 1
    made = []
    try:
        logits_p = model._logits_device(h_p)
        made.append(logits_p)
        logits_v = model._logits_device(h_v)
        made.append(logits_v)
        lp, lv = _host(logits_p), _host(logits_v)
        log.add("head", "head", "logits", compare(lp, _input0(lv, cols), (rows, cols)))
        idx_p, val_p, rm_p = model._greedy_device(logits_p)
        idx_v, val_v, rm_v = model._greedy_device(logits_v)
        made += [idx_p, val_p, rm_p, idx_v, val_v, rm_v]
        greedy_p = model._greedy_host(idx_p, val_p)  # [rows, cols]
        greedy_v = model._greedy_host(idx_v, val_v)[:, :cols]  # input 0
        differ = (greedy_p != greedy_v).nonzero().tolist()
        print(
            f"DRIFT width={log.width_mode} greedy input 0 vs plain: {len(differ)}/{rows * cols} users differ"
            + "".join(
                f"; (row {r}, col {c}): plain {int(greedy_p[r, c])} verify {int(greedy_v[r, c])}" for r, c in differ
            ),
            flush=True,
        )

        repeated = ttnn.concat([h_p] * n, dim=2)
        made.append(repeated)
        logits_r = model._logits_device(repeated)
        made.append(logits_r)
        lr = _host(logits_r)
        for t in range(n):
            block = lr[..., t * cols : (t + 1) * cols, :]
            log.add("head", "head", f"lm_head_rows[{t}]", compare(lp, block, (rows, cols)))
        idx_r, val_r, rm_r = model._greedy_device(logits_r)
        made += [idx_r, val_r, rm_r]
        greedy_r = model._greedy_host(idx_r, val_r).reshape(rows, n, cols)
        same = [bool(torch.equal(greedy_r[:, t], greedy_p)) for t in range(n)]
        print(f"DRIFT width={log.width_mode} greedy at {n * cols} rows (plain residual repeated) == plain: {same}")
    finally:
        for t in made:
            ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("n_layers", [8, 48])
def test_verify_drift_real_checkpoint(mesh_device, n_layers):
    model, gen, first = _load(mesh_device, n_layers)
    assert len(gen.slots) == model.rows * model.cols, "one user per chip"
    logs = [_drift(mesh_device, model, gen, first, mode) for mode in WIDTH_MODES]
    for log in logs:  # the first differences of both widths last, together
        log.summary()
