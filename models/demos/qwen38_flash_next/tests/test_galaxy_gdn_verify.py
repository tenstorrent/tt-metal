# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN verify program (tt/fused/gdn_verify.py) on the Galaxy (8, 4). Prepared in phase99 Round 2, NOT run yet: the
kernels have never been compiled. Short, ordered so a wrong kernel stops the run early (run_hw.sh stages gdnv_*).

(a) test_gdn_verify_bitwise_vs_gdn_decode[k]: one pass of k + 1 inputs per user from slot 0 gives every input's o and
    the state after it in slot t bit for bit equal to k + 1 single-token ttnn.transformer.gdn_decode calls; then, for
    every accepted a = 0..k (users take different a), the next pass from sel = a equals gdn_decode calls from the state
    after a + 1 inputs (the rejected inputs never seen). k = 0 is the plain step itself. Then settle: one token of
    zeros, beta = g = 0, from the selected slots leaves the live state bit for bit equal to them.
(b) test_gdn_verify_microbench: device time per call of the op at k = 0..4 (one layer's recurrence, the model's shapes:
    4 users of a mesh row, 12 value heads, dk = dv = 128, state in DRAM), against k + 1 gdn_decode calls; prints
    GDN_VERIFY_BENCH lines (per call, per extra row).
(d) test_selection_packed_write: GdnSlotSelection.write as one packed write + the device unpack (eager, then the
    captured trace) leaves the four selection tensors on every chip bit for bit equal to the host values; prints
    SELECTION_WRITE lines with the host time per write: the four separate writes vs the packed write + trace replay.
(c) test_stack4_verify_scan_on_vs_off: the 4-layer random stack of test_galaxy_slots (GDN, GDN + PLE, GDN, attention),
    two one-pass verify steps at k = 3 with different accepted counts per user, the scan on vs off: the same picks and,
    after settling, the same state bit for bit; prints STACK4 lines with the eager time of the verify steps, of the
    GDN layers' forward_verify_row alone (the GDN share), of the attention layer's verify block (the attention share),
    and of a plain decode step. The PLE over all rows (Round 4) and the attention over all rows (Round 5 projections,
    Round 6 the whole block with the block sum in prefix slots) are on with the scan; test_stack4_ple_rows_on_vs_off,
    test_stack4_attention_rows_on_vs_off (P3 only) and test_stack4_attention_slots_on_vs_off (P3 + P4) run each alone.
"""

import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.fused.gdn_verify import SEL_WIDTH, gdn_verify
from models.demos.qwen38_flash_next.tt.gdn_slots import (
    GdnSlotSelection,
    conv_selection_host,
    own_selection_host,
    ple_selection_host,
    selection_host_values,
)
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import L2_NORM_EPS

B, H, K, V = 4, 12, 128, 128  # per chip: the mesh row's 4 users, 12 value heads, dk = dv = 128
SCALE, EPS = K**-0.5, L2_NORM_EPS
MAX_K = 4
BENCH_CALLS = 50


def _up(mesh, x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG):
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chip0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _sel(mesh, values):
    row = torch.zeros(1, 1, 1, SEL_WIDTH, dtype=torch.int32)
    row[0, 0, 0, : len(values)] = torch.as_tensor(values, dtype=torch.int32)
    return _up(mesh, row, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _inputs(gen, tokens):
    """Token-major q, k [tokens * B, 1, H, K] (raw, varied lengths), v, beta, g (log decay < 0)."""
    rows = tokens * B
    q = torch.randn(rows, 1, H, K, generator=gen) * (0.5 + 3 * torch.rand(rows, 1, H, 1, generator=gen))
    k = torch.randn(rows, 1, H, K, generator=gen) * (0.5 + 3 * torch.rand(rows, 1, H, 1, generator=gen))
    v = torch.randn(rows, 1, H, V, generator=gen)
    beta = torch.rand(rows, 1, H, generator=gen)
    g = -torch.rand(rows, 1, H, generator=gen) * 2
    return q, k, v, beta, g


def _rows(x, t):
    return x[t * B : (t + 1) * B]


def _decode_chain(mesh, state, inputs, tokens):
    """tokens gdn_decode calls on a device copy of `state` (host [B, H, K, V]) -> (o per token, state after each)."""
    h = _up(mesh, state, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    outs, states = [], []
    for t in range(tokens):
        dev = [_up(mesh, _rows(x, t)) for x in inputs]
        o = ttnn.transformer.gdn_decode(*dev, h, scale=SCALE, eps=EPS)
        outs.append(_chip0(o))
        states.append(_chip0(h))
        for x in (*dev, o):
            ttnn.deallocate(x)
    ttnn.deallocate(h)
    return outs, states


def _slots(live, ahead):
    """Host copies of every slot: [live, ahead block 0, ...] (chip 0)."""
    a = _chip0(ahead)
    return [_chip0(live)] + list(a.split(B))


def _differ(a, b):
    return f"max |diff| {(a.double() - b.double()).abs().max():.3e}, {(a != b).sum()} elements"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("grouped", [False, True])
def test_gdn_verify_bitwise_vs_gdn_decode(mesh_device, k, grouped):
    """grouped: the grouped kernels (QWEN38_GDN_VERIFY_GROUPED), the same checks: bitwise gdn_decode's."""
    gen = torch.Generator().manual_seed(100 + k)
    tokens = k + 1
    h0 = torch.randn(B, H, K, V, generator=gen) * 0.1
    live = _up(mesh_device, h0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ahead = _up(mesh_device, torch.zeros(MAX_K * B, H, K, V), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    live_addr = live.buffer_address()

    # Pass 1 from slot 0
    first = _inputs(gen, tokens)
    dev = [_up(mesh_device, x) for x in first]
    sel = _sel(mesh_device, [0] * B)
    o = gdn_verify(*dev, live, ahead, sel, tokens, SCALE, EPS, grouped=grouped)
    o_ref, states_ref = _decode_chain(mesh_device, h0, first, tokens)
    assert live.buffer_address() == live_addr, "slot 0 is the live state, updated in place"
    got_o, slots = _chip0(o), _slots(live, ahead)
    for t in range(tokens):
        assert torch.equal(_rows(got_o, t), o_ref[t]), f"pass 1 o of input {t}: {_differ(_rows(got_o, t), o_ref[t])}"
        assert torch.equal(slots[t], states_ref[t]), f"pass 1 slot {t}: {_differ(slots[t], states_ref[t])}"
    print(f"GDN_VERIFY grouped={grouped} k={k} pass 1: o and {tokens} slots bitwise equal to gdn_decode")
    for x in (*dev, o, sel):
        ttnn.deallocate(x)

    # Pass 2 from sel = a, every a, the users on different a (the same device slots each time: restored first)
    saved = [s.clone() for s in slots]
    second = _inputs(gen, tokens)
    for a in range(tokens):
        accepted = [(a + u) % tokens for u in range(B)]
        ttnn.copy(_up(mesh_device, saved[0], memory_config=ttnn.DRAM_MEMORY_CONFIG), live)
        ttnn.copy(_up(mesh_device, torch.cat(saved[1:]), memory_config=ttnn.DRAM_MEMORY_CONFIG), ahead)
        dev = [_up(mesh_device, x) for x in second]
        sel = _sel(mesh_device, accepted)
        o = gdn_verify(*dev, live, ahead, sel, tokens, SCALE, EPS, grouped=grouped)
        start = torch.stack([saved[accepted[u]][u] for u in range(B)])
        o_ref, states_ref = _decode_chain(mesh_device, start, second, tokens)
        got_o, slots = _chip0(o), _slots(live, ahead)
        for t in range(tokens):
            assert torch.equal(_rows(got_o, t), o_ref[t]), f"a={a} pass 2 o of input {t}"
            assert torch.equal(slots[t], states_ref[t]), f"a={a} pass 2 slot {t}: {_differ(slots[t], states_ref[t])}"
        for x in (*dev, o, sel):
            ttnn.deallocate(x)
    print(f"GDN_VERIFY grouped={grouped} k={k} pass 2 from every accepted a = 0..{k}: bitwise equal to gdn_decode")

    # Settle: zeros, beta = g = 0, from slots (u % tokens): the live slot takes them bit for bit
    choice = [u % tokens for u in range(B)]
    slots = _slots(live, ahead)
    expected = torch.stack([slots[choice[u]][u] for u in range(B)])
    zeros = [
        _up(mesh_device, torch.zeros(shape))
        for shape in ((B, 1, H, K), (B, 1, H, K), (B, 1, H, V), (B, 1, H), (B, 1, H))
    ]
    sel = _sel(mesh_device, choice)
    o = gdn_verify(*zeros, live, ahead, sel, 1, SCALE, EPS, grouped=grouped)
    assert torch.isfinite(_chip0(o)).all()
    assert torch.equal(_chip0(live), expected), f"settle: {_differ(_chip0(live), expected)}"
    print(f"GDN_VERIFY grouped={grouped} k={k} settle: bitwise")
    for x in (*zeros, o, sel, live, ahead):
        ttnn.deallocate(x)


def _time_device(mesh, fn, calls):
    fn()  # compile and warm
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(calls):
        fn()
    ttnn.synchronize_device(mesh)
    return 1e3 * (time.perf_counter() - t0) / calls


def _time_traced(mesh, fn, calls):
    """Device-bound time per call: fn (returns its outputs) captured once in a trace, replayed back to back. The eager
    wall time of gdn_verify is host-bound (its program descriptor is built in Python per call: ~1.7 ms on the Galaxy,
    2026-11-24 [M]), which a traced decode step does not pay."""
    for out in fn():  # compile and warm outside the capture
        ttnn.deallocate(out)
    ttnn.synchronize_device(mesh)
    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = fn()
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(calls):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        return 1e3 * (time.perf_counter() - t0) / calls
    finally:
        ttnn.release_trace(mesh, trace_id)
        for out in outs:
            ttnn.deallocate(out)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=20_000_000)
def test_gdn_verify_microbench(mesh_device):
    """Wall time per call over BENCH_CALLS back-to-back calls (dispatch overlaps the device, so it is device-bound for
    ops of this size); the outputs are freed as they come."""
    gen = torch.Generator().manual_seed(7)
    live = _up(mesh_device, torch.randn(B, H, K, V, generator=gen) * 0.1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ahead = _up(mesh_device, torch.zeros(MAX_K * B, H, K, V), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    sel = _sel(mesh_device, [0] * B)
    results, traced, traced_grouped = {}, {}, {}
    for k in range(MAX_K + 1):
        tokens = k + 1
        dev = [_up(mesh_device, x) for x in _inputs(gen, tokens)]
        one = [_up(mesh_device, _rows(x, 0)) for x in _inputs(gen, 1)]

        def scan():
            ttnn.deallocate(gdn_verify(*dev, live, ahead, sel, tokens, SCALE, EPS))

        def chain():
            for _ in range(tokens):
                ttnn.deallocate(ttnn.transformer.gdn_decode(*one, live, scale=SCALE, eps=EPS))

        results[k] = (_time_device(mesh_device, scan, BENCH_CALLS), _time_device(mesh_device, chain, BENCH_CALLS))
        traced_scan = _time_traced(
            mesh_device, lambda: [gdn_verify(*dev, live, ahead, sel, tokens, SCALE, EPS)], BENCH_CALLS
        )
        traced_chain = _time_traced(
            mesh_device,
            lambda: [ttnn.transformer.gdn_decode(*one, live, scale=SCALE, eps=EPS) for _ in range(tokens)],
            BENCH_CALLS,
        )
        traced[k] = traced_scan
        print(
            f"GDN_VERIFY_BENCH_TRACED k={k} scan_ms={traced_scan:.4f} gdn_decode_x{tokens}_ms={traced_chain:.4f} "
            f"per_extra_row_ms={(traced_scan - traced[0]) / k if k else 0.0:.4f}"
        )
        # The grouped kernels (QWEN38_GDN_VERIFY_GROUPED): the same call, one group per core's units of one head
        grouped_ms = _time_traced(
            mesh_device,
            lambda: [gdn_verify(*dev, live, ahead, sel, tokens, SCALE, EPS, grouped=True)],
            BENCH_CALLS,
        )
        traced_grouped[k] = grouped_ms
        print(
            f"GDN_VERIFY_BENCH_TRACED_GROUPED k={k} scan_ms={grouped_ms:.4f} ungrouped_ms={traced_scan:.4f} "
            f"per_extra_row_ms={(grouped_ms - traced_grouped[0]) / k if k else 0.0:.4f}"
        )
        for x in (*dev, *one):
            ttnn.deallocate(x)
        scan_ms, chain_ms = results[k]
        extra = (scan_ms - results[0][0]) / k if k else 0.0
        print(
            f"GDN_VERIFY_BENCH k={k} scan_ms={scan_ms:.4f} gdn_decode_x{tokens}_ms={chain_ms:.4f} "
            f"per_extra_row_ms={extra:.4f} (x36 GDN layers: {36 * extra:.3f} ms per extra row)"
        )
    for x in (live, ahead, sel):
        ttnn.deallocate(x)
    assert results[0][0] > 0


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_stack4_verify_scan_on_vs_off(mesh_device):
    _stack4_on_vs_off(mesh_device, gdn=True, ple=True, attn=True, label="STACK4")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_stack4_ple_rows_on_vs_off(mesh_device):
    """The PLE over all rows alone (tt/ple_slots.py, Round 4), the GDN layers per token: isolates a PLE failure."""
    _stack4_on_vs_off(mesh_device, gdn=False, ple=True, label="PLE_STACK4")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_stack4_attention_rows_on_vs_off(mesh_device):
    """The attention's projections over all rows alone (Qwen38SlotAttention.forward_verify_rows, Round 5 P3), GDN and
    PLE per token: isolates an attention failure. Bitwise is expected (n <= 32 rows: the one-token matmul programs,
    rows independent); if only the state differs and the picks agree, the batched matmuls round differently."""
    _stack4_on_vs_off(mesh_device, gdn=False, ple=False, attn=True, attn_slots=False, label="ATTN_STACK4")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_stack4_attention_slots_on_vs_off(mesh_device):
    """The attention's whole block over all rows (Qwen38SlotAttention.forward_verify_slots, Round 6 P4, the block sum in
    prefix slots), GDN and PLE per token. Bitwise expected: every op but the block-sum chain is row-wise on <= 32 rows
    (the one-token tiles) and the chain is the decode's update op for op. A failure here with attn_stack4 passing points
    at P4 (test_galaxy_attention_verify_slots.py runs the layer alone per T)."""
    _stack4_on_vs_off(mesh_device, gdn=False, ple=False, attn=True, label="ATTN_SLOTS_STACK4")


def _stack4_on_vs_off(mesh_device, gdn, ple, label, attn=False, attn_slots=True):
    """Two one-pass verify steps at k = 3 on the 4-layer random stack with the verify-row paths on (the GDN layers'
    scan if gdn, the PLE over all rows if ple, the attention's projections over all rows if attn) vs off: the same
    picks and, after settling, the same state bit for bit; prints `label` lines with the eager step time and the GDN
    and attention layers' shares. attn_slots: with attn, the attention's whole block over all rows (P4) too; else its
    projections only (P3: the model gives no attention layer the block sum's prefix slots)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import (
        _model,
        _restore_state,
        _save_state,
        _session_state,
    )
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _grid, _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
    from models.demos.qwen38_flash_next.tt.spec_verify import OnePassVerifier

    k = 3
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(41))
    users = len(prompts)
    first = gen.prefill_forward(prompts).argmax(dim=-1)
    slots = list(gen.slots)
    saved = _save_state(model)
    g = torch.Generator().manual_seed(43)
    drafts = [torch.randint(10, min(cfg.vocab_size, 2000), (users, k), generator=g) for _ in range(2)]
    kept = [torch.tensor([1 + (u + s) % (k + 1) for u in range(users)]) for s in range(2)]
    active = torch.ones(users, dtype=torch.bool)
    gdn_layers = [layer.attention for layer in model.layers if layer.is_linear]

    gdn_ms = []

    def timed(fn):
        def wrapper(*args, **kwargs):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            ttnn.synchronize_device(mesh_device)
            gdn_ms.append(1e3 * (time.perf_counter() - t0))
            return out

        return wrapper

    ple_layers = [layer for layer in model.layers if layer.ple is not None]
    attn_layers = [layer for layer in model.layers if not layer.is_linear]
    attn_ms = []

    def timed_attention(fn):
        def wrapper(*args, **kwargs):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            ttnn.synchronize_device(mesh_device)
            attn_ms.append(1e3 * (time.perf_counter() - t0))
            return out

        return wrapper

    def run(scan):
        for m in gdn_layers:
            m.prefix_scan = scan and gdn
        for layer in ple_layers:
            layer.ple_prefix_scan = scan and ple
        for layer in attn_layers:
            layer.attention_verify_rows = scan and attn
            layer._attend_verify = timed_attention(layer._attend_verify)
        if scan and attn and not attn_slots:  # P3 only: no attention layer gets the block sum's prefix slots
            model._attention_scan_layers = lambda: []
        try:
            verifier = OnePassVerifier(model, k)  # prepares the slots when the scan is on
        finally:
            model.__dict__.pop("_attention_scan_layers", None)
        for layer in attn_layers:
            assert layer.attention_scan_ready == (scan and attn and attn_slots), "P4 on exactly when asked"
        if not scan:
            for m in gdn_layers:
                assert not m.scan_ready
            for layer in ple_layers:
                assert not layer.ple_scan_ready
        for m in gdn_layers:
            m.forward_verify_row = timed(m.forward_verify_row)
        picks, step_ms = [], []
        prev = first
        try:
            for s in range(2):
                inputs = torch.cat([prev[:, None], drafts[s]], dim=1)
                gdn_ms.clear()
                attn_ms.clear()
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                p = verifier.verify(
                    _grid(model, gen, inputs, 0, shape=(k + 1,)), _grid(model, gen, active, False, torch.bool)
                )
                ttnn.synchronize_device(mesh_device)
                step_ms.append((1e3 * (time.perf_counter() - t0), sum(gdn_ms), sum(attn_ms)))
                p_users = torch.stack([p[divmod(sl, model.cols)] for sl in slots])
                picks.append(p_users)
                verifier.commit(_grid(model, gen, kept[s], 0))
                prev = torch.stack([p_users[u, int(kept[s][u]) - 1] for u in range(users)])
        finally:
            for m in gdn_layers:
                del m.forward_verify_row  # back to the class method
            for layer in attn_layers:
                del layer._attend_verify
        model.settle_gdn_slots()
        return picks, _session_state(model, slots), step_ms

    off_picks, off_state, off_ms = run(scan=False)
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    gen.decode_forward(first, active=active, greedy=True)  # a plain step, for scale (then restored)
    ttnn.synchronize_device(mesh_device)
    plain_ms = 1e3 * (time.perf_counter() - t0)
    _restore_state(model, saved)
    on_picks, on_state, on_ms = run(scan=True)

    for s in range(2):
        print(
            f"{label} step {s} k={k}: verify off {off_ms[s][0]:.2f} ms (GDN {off_ms[s][1]:.2f}, attention "
            f"{off_ms[s][2]:.2f}), on {on_ms[s][0]:.2f} ms (GDN {on_ms[s][1]:.2f}, attention {on_ms[s][2]:.2f}); "
            f"plain decode step {plain_ms:.2f} ms [eager, synced]"
        )
    for s in range(2):
        assert torch.equal(
            on_picks[s], off_picks[s]
        ), f"step {s} picks: on {on_picks[s].tolist()} off {off_picks[s].tolist()}"
    differ = [n for n in off_state if not torch.equal(on_state[n], off_state[n])]
    assert not differ, f"state after two steps differs with the verify-row paths: {differ[:6]}"
    print(f"{label} on == off: picks and state bitwise")


SEL_TAPS, SEL_SLOTS, SEL_WRITES = 4, 4, 50  # the model's conv kernel; k = 3


def _selection_matches(mesh, selection, sel):
    """Every chip's four selection tensors equal the host values of sel -> [mismatching (name, chip)]."""
    rows, cols = sel.shape
    expected = {
        "sel": selection_host_values(sel),
        "conv_select": conv_selection_host(sel, SEL_TAPS, SEL_SLOTS),
        "ple_sel": ple_selection_host(sel),
        "own_sel": own_selection_host(sel),
    }
    bad = []
    for name, host in expected.items():
        chips = ttnn.get_device_tensors(getattr(selection, name if name != "sel" else "tensor"))
        for r in range(rows):
            for c in range(cols):
                got = ttnn.to_torch(chips[r * cols + c])
                want = host[r, c].reshape(got.shape).to(got.dtype)
                if not torch.equal(got, want):
                    bad.append((name, (r, c)))
    return bad


@torch.no_grad()
@parametrize_galaxy(trace_region_size=2_000_000)
def test_selection_packed_write(mesh_device):
    rows, cols = mesh_device.shape
    gen = torch.Generator().manual_seed(23)
    selection = GdnSlotSelection(mesh_device, rows, cols, SEL_TAPS)
    try:
        selection.slots = SEL_SLOTS
        selection.write(torch.zeros(rows, cols, dtype=torch.long))  # allocates at 4 slots (four writes)
        sels = [torch.randint(0, SEL_SLOTS, (rows, cols), generator=gen) for _ in range(3)]
        selection.write(sels[0])  # eager unpack (compiles)
        ttnn.synchronize_device(mesh_device)
        assert not _selection_matches(mesh_device, selection, sels[0]), "eager unpack"

        def four_writes(sel):  # the previous write: one copy_host_to_device_tensor per tensor
            selection._inputs.write(
                mesh_device, "sel", selection._host(selection_host_values(sel), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            )
            for name, host, dtype in (
                ("conv_select", conv_selection_host(sel, SEL_TAPS, SEL_SLOTS), ttnn.bfloat16),
                ("ple_sel", ple_selection_host(sel), ttnn.float32),
                ("own_sel", own_selection_host(sel), ttnn.float32),
            ):
                selection._inputs.write(mesh_device, name, selection._host(host, dtype, ttnn.TILE_LAYOUT))

        def timed(fn):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            for i in range(SEL_WRITES):
                fn(sels[i % 2])
            host_ms = 1e3 * (time.perf_counter() - t0) / SEL_WRITES
            ttnn.synchronize_device(mesh_device)
            return host_ms, 1e3 * (time.perf_counter() - t0) / SEL_WRITES

        four = timed(four_writes)
        eager = timed(selection.write)
        selection.capture_trace()
        selection.write(sels[1])
        ttnn.synchronize_device(mesh_device)
        assert not _selection_matches(mesh_device, selection, sels[1]), "traced unpack"
        traced = timed(selection.write)
        selection.write(sels[2])
        ttnn.synchronize_device(mesh_device)
        assert not _selection_matches(mesh_device, selection, sels[2]), "traced unpack after the timing"
        for label, (host_ms, wall_ms) in (("four_writes", four), ("packed_eager", eager), ("packed_traced", traced)):
            print(f"SELECTION_WRITE {label} host_ms={host_ms:.3f} wall_ms={wall_ms:.3f}")
    finally:
        selection.free()
