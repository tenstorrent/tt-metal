"""CPU: P_ZC_S3_DEFER (pfrate 12-01): the S3 hooks take device copies inside the forward and read them in take(); the captured rows equal the immediate reads.
(.45 [M]: S3 capture with immediate reads cost ~0.12 s per small-delta request: 0.41 vs 0.28 s with S3 off.) A fake ttnn stands in for the device tensors."""
import sys
import types

import torch

from pf_two_node import zc_s3 as S


class FakeT:
    def __init__(self, shards):
        self.shards = shards
        self.shape = shards[0].shape


def install_fake_ttnn(monkeypatch):
    fake = types.SimpleNamespace(
        DRAM_MEMORY_CONFIG=None,
        clone=lambda t, memory_config=None: FakeT([s.clone() for s in t.shards]),
        deallocate=lambda t: None,
        get_device_tensors=lambda t: t.shards,
        to_torch=lambda s: s,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    return fake


def test_deferred_reads_equal_immediate(monkeypatch):
    install_fake_ttnn(monkeypatch)
    sp, tp, rows = 2, 2, 512  # (4 chips x 128 own rows)
    n, s0 = 400, 0
    streams = FakeT([torch.randn(1, 1, rows // (sp * tp), S.HC * S.HIDDEN) for _ in range(sp * tp)])
    pos = list(range(n - S.TAP_ROWS, n))
    imm = S.own_rows(streams, pos, s0, sp, tp, rows)
    cap = types.SimpleNamespace(sp=sp, tp=tp, res={}, pending=[], armed=(n, s0, rows))
    cap.pending.append(("tap", 37, S._ttnn().clone(streams), pos, s0, rows))
    for q in range(sp * tp):  # the model overwrites its buffer after the layer: the copy must not see it
        streams.shards[q].zero_()
    r = S.S3Capture.take(cap)
    want = imm.reshape(len(pos), S.HC, S.HIDDEN).mean(dim=1)
    assert torch.equal(r["taps"][37], want) and torch.equal(r["tap_parts"][37][0][1], want)


def _fake_slice(t, b, e, memory_config=None):
    return FakeT([s[b[0] : e[0], b[1] : e[1], b[2] : e[2], b[3] : e[3]].clone() for s in t.shards])


def test_sliced_copies_equal_full_reads(monkeypatch):
    """P_ZC_S3_SLICE: only the 32-aligned row ranges holding the positions are copied (and read); the rows equal own_rows() of the whole tensor,
    for own-rows tensors (positions spanning two chips) and row-split TP-replicated ones, single rows and the 128-row tap window."""
    fake = install_fake_ttnn(monkeypatch)
    fake.slice = _fake_slice
    sp, tp, rows = 4, 2, 1280  # own rows: 160 a chip (not a multiple of the 128-row window: windows cross chips)
    for layout_rows in (rows // (sp * tp), rows // sp):
        t = FakeT([torch.randn(1, 1, layout_rows, 64) for _ in range(sp * tp)])
        for n in (128, 150, 161, 300, 777, 1280):
            for pos in (list(range(n - S.TAP_ROWS, n)), [n - 1]):
                sc = S.slice_copy(t, pos, 0, sp, tp, rows)
                assert all((hi := _p[0].shards[0].shape[-2]) <= layout_rows and _p[1] % 32 == 0 for _p in sc["parts"])
                assert sum(_p[0].shards[0].shape[-2] for _p in sc["parts"]) <= len(pos) + 2 * 64
                assert torch.equal(S.own_rows_sliced(sc, pos), S.own_rows(t, pos, 0, sp, tp, rows)), (layout_rows, n, len(pos))


def test_take_with_sliced_copies(monkeypatch):
    fake = install_fake_ttnn(monkeypatch)
    fake.slice = _fake_slice
    monkeypatch.setenv("P_ZC_S3_SLICE", "1")
    sp, tp, rows = 2, 2, 512
    n, s0 = 400, 0
    streams = FakeT([torch.randn(1, 1, rows // (sp * tp), S.HC * S.HIDDEN) for _ in range(sp * tp)])
    pos = list(range(n - S.TAP_ROWS, n))
    want = S.own_rows(streams, pos, s0, sp, tp, rows).reshape(len(pos), S.HC, S.HIDDEN).mean(dim=1)
    cap = types.SimpleNamespace(sp=sp, tp=tp, res={}, pending=[("tap", 37, S.slice_copy(streams, pos, s0, sp, tp, rows), pos, s0, rows)], armed=(n, s0, rows))
    for q in range(sp * tp):
        streams.shards[q].zero_()
    r = S.S3Capture.take(cap)
    assert torch.equal(r["taps"][37], want)


def _fake_capture(monkeypatch, sp=8, tp=4, rows=5120, nlayers=40):
    """an S3Capture over a fake 32-chip model: layer i returns an object with .streams / .pre (own-rows tensors), the pool hook sees a row-split p"""
    fake = install_fake_ttnn(monkeypatch)
    fake.slice = _fake_slice
    monkeypatch.setattr(S, "HIDDEN", 8)  # (small streams: the hooks' logic, not the sizes)
    per = rows // (sp * tp)
    mk = lambda w, r=per: FakeT([torch.zeros(1, 1, r, w) for _ in range(sp * tp)])  # noqa: E731

    class Out:
        def __init__(self):
            self.streams, self.pre = mk(S.HC * S.HIDDEN, per), mk(8, per)
            self.streams.shards = [torch.randn_like(x) for x in self.streams.shards]

    cmp_mod = types.ModuleType("compressor")

    class TtCompressor:
        def _pool(self, p):
            return p

    cmp_mod.TtCompressor = TtCompressor
    for name in ("models", "models.demos", "models.demos.deepseek_v41_flash_d_p", "models.demos.deepseek_v41_flash_d_p.tt"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "models.demos.deepseek_v41_flash_d_p.tt.compressor", cmp_mod)
    sys.modules["models.demos.deepseek_v41_flash_d_p.tt"].compressor = cmp_mod
    comp = TtCompressor()

    p_pool = mk(1024, rows // sp)
    p_pool.shards = [torch.randn_like(x) for x in p_pool.shards]
    built = {}

    def model_layer(i, h, start, st, end=None):  # (prebuilt outputs: the fake model costs ~nothing, as the hooks are what is measured)
        if i in S.PREVCS_LAYERS:
            TtCompressor._pool(comp, p_pool)
        if i not in built:
            built[i] = Out()
        return built[i]

    model = types.SimpleNamespace(layer=model_layer, mesh=types.SimpleNamespace(shape=(sp, tp)))
    runtime = types.SimpleNamespace(model=model)
    cap = S.S3Capture(runtime)
    return cap, model, Out, nlayers


def test_prof_counts_and_nogdt_same_rows(monkeypatch):
    """P_ZC_S3_PROF: the armed hooks report host ms per part (gdt / copy / hook_layer / hook_pool / model_layer) and shape_eq;
    P_ZC_S3_NOGDT (fix candidate: no get_device_tensors in the forward) captures the same rows."""
    monkeypatch.setenv("P_ZC_S3_DEFER", "late")
    monkeypatch.setenv("P_ZC_S3_SLICE", "1")
    monkeypatch.setenv("P_ZC_S3_PROF", "1")
    res = {}
    for nogdt in ("0", "1"):
        monkeypatch.setenv("P_ZC_S3_NOGDT", nogdt)
        torch.manual_seed(0)
        cap, model, Out, nl = _fake_capture(monkeypatch)
        n, s0, rows = 4000, 0, 5120
        cap.arm(n, s0, rows)
        h = Out()
        for i in range(nl):
            h = model.layer(i, h, s0, None)
        r = cap.take()
        prof = r.pop("prof")
        assert prof["hook_layer_n"] == nl and prof["hook_pool_n"] == len(S.PREVCS_LAYERS) and prof["copy_n"] >= len(S.TAP_LAYERS) + 2 + len(S.PREVCS_LAYERS)
        if nogdt == "0":
            assert prof["gdt_n"] > 0 and prof["shape_eq"] is True
        else:
            assert "gdt_n" not in prof  # (no per-chip tensor list in the forward; take() reads outside the profile)
        res[nogdt] = r
    a, b = res["0"], res["1"]
    assert set(a["taps"]) == set(b["taps"]) == set(S.TAP_LAYERS) and all(torch.equal(a["taps"][k], b["taps"][k]) for k in a["taps"])
    assert torch.equal(a["headin"][0], b["headin"][0]) and set(a["prevcs"]) == set(b["prevcs"])


def test_hook_python_overhead_bench(monkeypatch, capsys):
    """CPU microbench: the hooks' own Python cost over an armed 40-layer chunk (armed minus unarmed time of the same fake 32-chip model, whose layers
    return prebuilt tensors). The fake ttnn calls cost ~nothing, so this bounds everything EXCEPT the real ttnn calls (get_device_tensors / slice / clone)."""
    import time

    monkeypatch.setenv("P_ZC_S3_DEFER", "late")
    monkeypatch.setenv("P_ZC_S3_SLICE", "1")
    monkeypatch.setenv("P_ZC_S3_PROF", "0")
    cap, model, Out, nl = _fake_capture(monkeypatch)
    outs = [Out() for _ in range(nl)]

    def run(armed):
        if armed:
            cap.arm(4000, 0, 5120)
        t0 = time.perf_counter()
        for i in range(nl):
            model.layer(i, outs[i - 1], 0, None)
        dt = time.perf_counter() - t0
        if armed:
            cap.take()
        return dt

    base = min(run(False) for _ in range(5))
    arm = min(run(True) for _ in range(5))
    with capsys.disabled():
        print(f"\nS3 hooks Python overhead (fake ttnn, 40 layers, 32 chips): armed {arm * 1e3:.2f} ms - unarmed {base * 1e3:.2f} ms = {(arm - base) * 1e3:.2f} ms")
    assert arm - base < 0.036  # (well below the 36 ms measured on .45 -> the cost is in the real ttnn calls, not the Python of the hooks)


def test_layer_dump_rows(monkeypatch):
    """P_ZC_LAYER_DUMP: every layer's input streams at n-1 (the per-layer P-vs-D compare) = own_rows of that layer's input."""
    monkeypatch.setenv("P_ZC_S3_DEFER", "late")
    monkeypatch.setenv("P_ZC_S3_SLICE", "1")
    monkeypatch.setenv("P_ZC_LAYER_DUMP", "/nonexistent")
    torch.manual_seed(1)
    cap, model, Out, nl = _fake_capture(monkeypatch)
    n, s0, rows = 4000, 0, 5120
    cap.arm(n, s0, rows)
    h = Out()
    ins = {}
    for i in range(nl):
        ins[i] = S.own_rows(h.streams, [n - 1], s0, cap.sp, cap.tp, rows)[0].reshape(S.HC, S.HIDDEN)
        h = model.layer(i, h, s0, None)
    r = cap.take()
    assert set(r["layers"]) == set(range(nl)) and all(torch.equal(r["layers"][i], ins[i]) for i in range(nl))
