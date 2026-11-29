# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where a speculative verify pass's fixed device cost goes: traced device time of each part of one pass, a plain
decode step's version (one input per user) vs the verify version (k + 1 inputs per user, the verify-row paths on: GDN
prefix scan, PLE rows, attention P3 + P4), on the 4-layer random stack of test_galaxy_slots (GDN, GDN + PLE, GDN,
attention) after a prefill, on the Galaxy (8, 4).

On 48 layers (2026-11-26, real checkpoint) a k = 1 verify step took 126 ms on device against 65 ms for a plain step, and
only ~3 ms more per further input: a ~45 ms fixed cost per pass, ~0.7 ms per layer [D]. Code reading attributes ~21-25
ms of it (phase99 FIXED_OVERHEAD.md); this test measures it per part instead of guessing:

  unpack   the pass's input sets unpacked (k + 1 sets; a plain step unpacks one)
  rows     verify_attention_rows: the attention fields of all inputs, one concat per field (verify only)
  embed    the embedding of the pass's ids
  L<i>.layer   one decoder layer's whole forward (PLE, HC, mixer, MoE)
  L<i>.mixer   its GDN / attention block alone (Qwen38FlashNextDecoderLayer._attend_slots)
  L<i>.ple     its PLE term alone (the PLE layer)
  L<i>.moe     its MoE alone (the stack has 64 experts, not 512: its MoE cost is not the model's; the 512-expert MoE at
               verify shapes is test_galaxy_moe_verify_rows)
  pass     the embedding + all layers (Qwen38FlashNextModel._run_slot_layers)
  head     final norm, LM head, greedy candidates (_verify_greedy)

Each part is captured in its own trace and replayed back to back (state tensors are overwritten in place: the timing
is valid, the values are not). Prints `LAYER_COST k=<k> part=<name> kind=<gdn|attention|...> decode_ms=.. verify_ms=..
extra_ms=..` lines and, per layer kind, the extra per layer scaled to the model's 36 GDN + 12 attention layers.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_verify_layer_costs.py -s | grep LAYER_COST
"""

import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_attention import verify_attention_rows
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.spec_verify import VerifyPass

REPLAYS = 20
REAL_ISL, REAL_MAX_SEQ_LEN = 1024, 2048  # e2e48_scan's
REAL_KS = (1, 3)
MODEL_GDN_LAYERS, MODEL_ATTENTION_LAYERS = 36, 12  # Qwen3.8-Flash-Next's 48 layers


def time_traced(mesh, fn, replays=REPLAYS):
    """fn (returns the tensors it made) captured in a trace after one eager warm-up call, replayed back to back -> ms per
    replay. The warm-up's and the capture's outputs are freed."""
    for t in fn():
        ttnn.deallocate(t)
    ttnn.synchronize_device(mesh)
    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = fn()
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        return 1e3 * (time.perf_counter() - t0) / replays
    finally:
        ttnn.release_trace(mesh, trace_id)
        for t in outs:
            ttnn.deallocate(t)


def layer_kind(layer):
    kind = "gdn" if layer.is_linear else "attention"
    return kind + ("+ple" if layer.ple is not None else "")


def _random_stack(mesh_device):
    """The 4-layer random stack of test_galaxy_slots after a short prefill -> (model, gen, vocab)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    gen.prefill_forward(_repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(41)))
    return model, gen, cfg.vocab_size


def _real_checkpoint(mesh_device, n_layers):
    """The first n_layers of the real checkpoint (512 experts) after a prefill of the e2e bench's prompts: 32 users,
    ISL 1024, a distinct report passage each (perf/bench.py long_text_tokens), max_seq_len 2048 as e2e48_scan's
    (isl 1024 + osl 64 + k 3, rounded up to 1024) -> (model, gen, vocab)."""
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.perf import bench
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    gen = Qwen38FlashNextGenerator.from_pretrained(mesh_device, n_layers=n_layers, max_seq_len=REAL_MAX_SEQ_LEN)
    model = gen.model
    tokenizer = AutoTokenizer.from_pretrained(model.args.CKPT_DIR)
    ids = bench.long_text_tokens(tokenizer, model.rows * model.cols, REAL_ISL)
    gen.prefill_forward([row for row in ids])
    return model, gen, model.args.vocab_size


def _enable_verify_rows(model, k):
    """Every verify-row path on (GDN prefix scan, attention P3 + P4, PLE rows) with prefix slots for k drafts."""
    for layer in model.layers:
        if layer.is_linear:
            layer.attention.prefix_scan = True
        else:
            layer.attention_verify_rows = True
        if layer.ple is not None:
            layer.ple_prefix_scan = True
    model.prepare_gdn_scan(k)
    for layer in model.layers:
        ready = layer.attention.scan_ready if layer.is_linear else layer.attention_scan_ready
        assert ready, f"layer {layer.layer_idx}: verify-row path not ready"
        assert layer.ple is None or layer.ple_scan_ready, f"layer {layer.layer_idx}: PLE rows not ready"


def _part_rows(name, kind, decode_ms, verify_ms, k, stack):
    """One part's LAYER_COST line (read_run.py parses it; the stack field names the weights) -> verify - decode ms."""
    extra = verify_ms - decode_ms
    print(
        f"LAYER_COST k={k} part={name} kind={kind} decode_ms={decode_ms:.4f} verify_ms={verify_ms:.4f} "
        f"extra_ms={extra:.4f} stack={stack}",
        flush=True,
    )
    return extra


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("k", [1, 3])
def test_verify_pass_costs_by_part(mesh_device, k):
    model, gen, vocab = _random_stack(mesh_device)
    _enable_verify_rows(model, k)
    _costs_by_part(mesh_device, model, gen, vocab, k, stack="random4")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("n_layers", [12, 24])
def test_verify_pass_costs_real_checkpoint(mesh_device, n_layers):
    """As test_verify_pass_costs_by_part on the first n_layers of the real checkpoint (512 experts, ISL 1024, 32
    users): the 4-layer random stack explains ~21 of the 48-layer step's ~61 ms over plain (2026-11-26 night); whether
    the rest grows with depth (12 vs 24) or sits between the layers (pass vs the sum of the layer parts). Slots for
    k = 3, as e2e48_scan's (k 1 2 3); k = 1 and 3 on one model load."""
    model, gen, vocab = _real_checkpoint(mesh_device, n_layers)
    _enable_verify_rows(model, max(REAL_KS))
    for k in REAL_KS:
        _costs_by_part(mesh_device, model, gen, vocab, k, stack=f"real{n_layers}")


def _costs_by_part(mesh_device, model, gen, vocab, k, stack):
    """Traced device time of each part of a k-draft verify pass vs a plain step (LAYER_COST lines) and the extras
    scaled to 48 layers (LAYER_COST_48L)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_attention_verify_slots import _pass

    cfg = SimpleNamespace(vocab_size=vocab)  # what _pass reads
    owned = []
    inputs, steps = _pass(model, gen, cfg, k + 1, seed=7, owned=owned)
    plain = steps[0]
    assert plain.mode == "decode"
    # As Qwen38FlashNextModel._verify_pass builds it: token-major ids (row t * cols + c is user c's input t).
    ids = torch.stack([s.ids.reshape(model.rows, -1) for s in steps], dim=1).reshape(model.rows, -1)
    vpass = VerifyPass(steps, ids, ids_device=model._verify_ids(steps))
    vpass.ple_rows = getattr(inputs, "ngram_stacked", None)  # the chip rows' stacked n-gram rows, as _verify_pass
    if vpass.ids_device is not None:
        owned.append(vpass.ids_device)
    vpass.attention_rows = verify_attention_rows(steps, owned, model.args.max_seq_len)
    passes = {"decode": plain, "verify": vpass}
    h = {m: model._embed(p.ids.reshape(model.rows, -1), ids=p.ids_device) for m, p in passes.items()}
    owned += list(h.values())
    extra = {}

    def both(name, kind, make):
        """make(mode) -> fn returning its new tensors; None skips that mode (0 ms)."""
        ms = {m: (time_traced(mesh_device, make(m)) if make(m) is not None else 0.0) for m in passes}
        extra[name] = (kind, _part_rows(name, kind, ms["decode"], ms["verify"], k, stack))

    def unpack(mode):
        def fn():
            made = []
            sets = model.verify_device_sets(inputs, made)
            for s in sets if mode == "verify" else sets[:1]:
                model._decode_pass(s, made)
            return made

        return fn

    both("unpack", "pass", unpack)
    both(
        "rows",
        "pass",
        lambda m: None if m == "decode" else (lambda: _rows_made(steps, model.args.max_seq_len)),
    )
    both(
        "embed",
        "pass",
        lambda m: lambda: [model._embed(passes[m].ids.reshape(model.rows, -1), ids=passes[m].ids_device)],
    )

    for layer in model.layers:
        i, kind = layer.layer_idx, layer_kind(layer)
        both(f"L{i}.layer", kind, lambda m: lambda: [layer.forward(h[m], mode=m, slots=passes[m])])
        x = {}
        for m in passes:
            x[m], gains = layer.attn_hc.forward_pre(h[m])
            ttnn.deallocate(gains)
        owned += list(x.values())
        # The block frees its input: each call gets a copy (one clone, in both modes).
        both(f"L{i}.mixer", kind, lambda m: lambda: [layer._attend_slots(ttnn.clone(x[m]), passes[m])])
        both(f"L{i}.moe", kind, lambda m: lambda: [layer.moe.forward(x[m])])
        if layer.ple is not None:
            both(f"L{i}.ple", kind, lambda m: lambda: [layer._ple_slots(h[m], passes[m])])

    both("pass", "pass", lambda m: lambda: [model._run_slot_layers(passes[m])])
    out = {m: model._run_slot_layers(p) for m, p in passes.items()}
    owned += list(out.values())
    both("head", "pass", lambda m: lambda: list(model._verify_greedy(out[m])))

    # Per layer kind: the mixer's (and PLE's) extra per layer, scaled to the model's layer counts. The random stack's
    # MoE has 64 experts: its extra is reported, not scaled (the 512-expert MoE's is test_galaxy_moe_verify_rows');
    # the real checkpoint's is scaled.
    def mean(names):
        vals = [extra[n][1] for n in names]
        return sum(vals) / len(vals) if vals else 0.0

    gdn = mean([n for n, (kd, _) in extra.items() if n.endswith(".mixer") and kd.startswith("gdn")])
    attn = mean([n for n, (kd, _) in extra.items() if n.endswith(".mixer") and kd.startswith("attention")])
    # Per layer: its whole forward minus its own mixer, MoE and PLE term (the PLE is counted once, separately).
    layers = [n for n in extra if n.endswith(".layer")]
    rest = (
        sum(
            extra[n][1]
            - sum(extra[p][1] for p in (n[: -len("layer")] + s for s in ("mixer", "moe", "ple")) if p in extra)
            for n in layers
        )
        / len(layers)
        if layers
        else 0.0
    )
    ple = sum(e for n, (_, e) in extra.items() if n.endswith(".ple"))
    per_pass = sum(extra[n][1] for n in ("unpack", "rows", "embed", "head"))
    moe = mean([n for n in extra if n.endswith(".moe")])
    between = extra["pass"][1] - sum(extra[n][1] for n in layers) - extra["embed"][1]
    moe_note = "MoE not scaled (64-expert stack)" if stack == "random4" else f"MoE {moe:.3f} x 48 = {moe * 48:.1f} ms"
    print(
        f"LAYER_COST_48L k={k} stack={stack}: GDN mixer {gdn:.3f} ms/layer x {MODEL_GDN_LAYERS} = {gdn * MODEL_GDN_LAYERS:.1f} ms, "
        f"attention mixer {attn:.3f} x {MODEL_ATTENTION_LAYERS} = {attn * MODEL_ATTENTION_LAYERS:.1f} ms, "
        f"PLE {ple:.2f} ms (once), HC / norms / rest of a layer {rest:.3f} x 48 = {rest * 48:.1f} ms, per pass "
        f"(unpack, rows, embed, head) {per_pass:.2f} ms; {moe_note}; between the layers {between:.3f} ms on "
        f"{len(layers)} layers (pass {extra['pass'][1]:.2f} ms) [traced, extra over plain]",
        flush=True,
    )
    for t in owned:
        ttnn.deallocate(t)
    inputs.free()


def _rows_made(steps, max_seq_len):
    made = []
    verify_attention_rows(steps, made, max_seq_len)
    return made
