# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_RFP2_FINAL_SIZES (CPU only, the pone wire fakes of test_pone_wire_cpu): one more traced final size between the 1024 lane and 5120.

* off (default): request_size / plan_chunks / resume_chunks and the boot warm's and capture pass's chunk sequences equal a frozen copy of the
  outputs of the two-size code (tests/frozen/rfp2_final_sizes_off.json, made on the base commit);
* "3072": the sizes are 1024 / 3072 / 5120, a request runs the smallest size its computed span fits (images the largest), the composed and
  explicit size lists take 3072, the 3072 size's warm and capture lists, its planned key list, the trace-region budget check.
"""

import contextlib
import json
import os
import sys
import types

import pytest

from models.demos.blackhole.deepseek_v41_flash.tests import test_pone_wire_cpu as T
from models.demos.blackhole.deepseek_v41_flash.tests.test_pone_wire_cpu import (  # noqa: F401 (fixtures)
    env,
    expect_error,
)
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

CH, LANE, S3 = T.CH, T.LANE, 3072
FROZEN = os.path.join(os.path.dirname(__file__), "frozen", "rfp2_final_sizes_off.json")
SPANS = [1, 2, 63, 64, 127, 128, 512, 700, 1000, 1023, 1024, 1025, 1500, 2000, 2047, 2048, 2049, 2560, 2600, 3000, 3071, 3072,
         3073, 3584, 3624, 4000, 4096, 4097, 5119, 5120, 5121, 6000, 10240, 10317, 12000]  # fmt: skip
STARTS = [0, 512, 1024, 3072, 5120]


@pytest.fixture
def bringup_stub():
    """the warm's ring select imports d_p attention, which imports ttnn.bringup (not built on a CPU host): a stand-in for that one name, and
    every models.* module first imported under it dropped afterwards (other tests see the host as it is)"""
    import ttnn

    try:
        import ttnn.bringup.grouped_matmul_ttnn  # noqa: F401

        yield
        return
    except ImportError:
        pass
    before = set(sys.modules)

    b, g = types.ModuleType("ttnn.bringup"), types.ModuleType("ttnn.bringup.grouped_matmul_ttnn")
    g.supported = lambda *a, **k: False
    g.__getattr__ = lambda name: (lambda *a, **k: 1)  # (any other name attention imports: max_row_split, ...)
    b.grouped_matmul_ttnn = g
    sys.modules["ttnn.bringup"], sys.modules["ttnn.bringup.grouped_matmul_ttnn"] = b, g
    had = hasattr(ttnn, "bringup")
    ttnn.bringup = b
    try:
        yield
    finally:
        for k in set(sys.modules) - before:  # (the stub and the Python modules imported under it; never an extension's)
            if k.startswith(("ttnn.bringup", "models.")):
                sys.modules.pop(k, None)
        if not had:
            del ttnn.bringup


def _served(env, hit_max="4"):
    """the served Phase B lane flags (rel10 catalog: START_CLASS_SIZES "" = every size, main-size hit traces on)"""
    for k in ("DSV41_PONE_LANE", "PONE_WIRE_RESUME", "PONE_P_TRACE_LANE_RESUME", "PONE_TAIL_RESUME_B", "PONE_TAIL", "PONE_P_TRACE_B",
              "PONE_P_TRACE_START_CLASS", "DSV41_PFOPT_HIT_TRACES"):  # fmt: skip
        env.setenv(k, "1")
    env.setenv("PONE_P_TRACE_START_CLASS_SIZES", "")
    env.setenv("DSV41_PFOPT_HIT_MAX", hit_max)
    env.setenv("PONE_TAIL_STAIR", "split")


def _calls(p):
    return [[c["lo"], c["hi"], c["size"], c["last"]] for c in p.runtime.calls]


# ---- off: the two-size path unchanged ---------------------------------------------------------------------------------------------------------
def test_off_sizes_equal_the_frozen_two_size_outputs(env):
    fz = json.load(open(FROZEN))["sizes"]
    for lm in ("", "2048"):
        _served(env)
        if lm:
            env.setenv("DSV41_PONE_LANE_MAX", lm)
        want = fz[f"lane_max={lm or 'default'}"]
        assert [
            [s, n, img, PD.request_size(s, s + n, (LANE, CH), image=img)]
            for s in STARTS
            for n in SPANS
            for img in (False, True)
        ] == want["request_size"]
        got = []
        for s in STARTS:
            for n in SPANS:
                size = PD.request_size(s, s + n, (LANE, CH))
                for split in ("split", "off"):
                    env.setenv("PONE_TAIL_STAIR", split)
                    got.append([s, n, split, [list(c) for c in PD.plan_chunks(s, s + n, (size,), total=s + n)],
                                [list(c) for c in PD.plan_chunks(s, s + n, (LANE, CH), total=s + n)]])  # fmt: skip
                env.setenv("PONE_TAIL_STAIR", "split")
        assert got == want["plan_chunks"]
        cap = PD.PCapacity(step_tokens=CH, sizes=(LANE, CH))
        assert [[s, n, [list(c) for c in PD.resume_chunks(s, s + n, cap=cap)]] for s in STARTS for n in SPANS] == want[
            "resume_chunks"
        ]


def test_off_warm_and_capture_equal_the_frozen_two_size_outputs(env, bringup_stub):
    fz = json.load(open(FROZEN))["backend"]
    _served(env)
    ft, m, p, st, tl, be = T.mk_lane()
    T._hooks(p)
    assert dict(WARM_REQUESTS=list(be.WARM_REQUESTS), trace_b=list(be._trace_b_requests()), lane_requests=list(be._lane_requests()),
                lane_hits=[list(x) for x in be._lane_hits()], main_hits=[list(x) for x in be._main_hits()]) == fz["lists"]  # fmt: skip
    assert be._added() == () and be._size_requests() == () and be._size_hits() == []
    be.warm(0)
    assert _calls(p) == fz["warm_calls"]
    ft, m, p, st, tl, be = T.mk_lane()
    T._hooks(p)
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = T.FakeTraceSet(), False, {}
    be.capture_traces(7)
    assert _calls(p) == fz["capture_calls"] and "size_traces" not in be.stats


def test_off_compose_unchanged(env):
    for e in (
        {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1"},
        {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1", "PONE_WIRE_RESUME": "1"},
    ):
        a = dict(e)
        PW.compose_env(a, log=lambda s: None)
        assert a["DSV41_PONE_SIZES"] == "1024,5120" and a["PONE_P_SIZES"] == "5120,1024"
    assert PD.final_sizes({}) == () and PD.final_sizes({"DSV41_RFP2_FINAL_SIZES": " "}) == ()


# ---- on: sizes ----------------------------------------------------------------------------------------------------------------------------------
def test_request_size_every_suffix(env):
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    S = (LANE, S3, CH)
    for start in (0, 512, 1024, 4096, 5120, 70144):
        for span in range(1, CH + 1):
            want = LANE if span <= 1024 else S3 if span <= 3072 else CH
            assert PD.request_size(start, start + span, S) == want, (start, span)
            assert PD.request_size(start, start + span, S, image=True) == CH  # (images: the main size)
        for span in (5121, 6000, 10240, 100000):
            assert PD.request_size(start, start + span, S) == CH
    assert PD.request_size(0, 2000, (LANE, CH)) == CH  # (two sizes: the two-size rule)
    env.setenv("DSV41_PONE_LANE_MAX", "512")
    assert PD.request_size(0, 700, S) == S3 and PD.request_size(0, 512, S) == LANE
    env.delenv("DSV41_RFP2_FINAL_SIZES")
    assert PD.request_size(0, 2000, S) == CH  # (flag off: the old rule even with three sizes given)


def test_plan_chunks_on_the_request_size(env):
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    env.setenv("PONE_TAIL_STAIR", "split")
    S = (LANE, S3, CH)
    for span in range(1, 12001, 7):
        size = PD.request_size(0, span, S)
        ch = PD.plan_chunks(0, span, (size,), total=span)
        assert all(c.size == size for c in ch) and ch[-1].hi == span
        if size == S3:
            assert ch == [PD.PChunk(0, span, S3)]  # (a 3072 request is one final chunk)


def test_legal_sizes_and_compose(env, expect_error):
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    env.setenv("DSV41_PONE_SIZES", "1024,5120")  # (the catalog's explicit value)
    assert PD.legal_sizes(5120) == (LANE, S3, CH)
    e = {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1", "PONE_WIRE_RESUME": "1", "DSV41_RFP2_FINAL_SIZES": "3072"}
    PW.compose_env(e, log=lambda s: None)
    assert e["DSV41_PONE_SIZES"] == "1024,5120,3072" and e["PONE_P_SIZES"] == "5120,1024,3072"
    if "PONE_P_TRACE_START_CLASS_SIZES" in e:
        assert e["PONE_P_TRACE_START_CLASS_SIZES"] == "1024,3072"
    e = {"DSV41_PONE": "1", "DSV41_PONE_LANE": "1", "DSV41_RFP2_FINAL_SIZES": "3072", "DSV41_PONE_SIZES": "1024,5120",
         "PONE_P_SIZES": "5120,1024", "PONE_P_TRACE_START_CLASS_SIZES": ""}  # fmt: skip
    PW.compose_env(e, log=lambda s: None)
    assert (e["DSV41_PONE_SIZES"], e["PONE_P_SIZES"], e["PONE_P_TRACE_START_CLASS_SIZES"]) == (
        "1024,5120,3072",
        "5120,1024,3072",
        "",
    )
    with expect_error(ValueError, "DSV41_RFP2_FINAL_SIZES"):
        PD.final_sizes({"DSV41_RFP2_FINAL_SIZES": "3000"})
    assert PW.final_sizes_errors({"DSV41_RFP2_FINAL_SIZES": "3072"}, (LANE, S3, CH), CH, 1044480) == []
    assert PW.final_sizes_errors({"DSV41_RFP2_FINAL_SIZES": "3072"}, (S3, CH), CH, 1044480)  # (no lane)
    assert PW.final_sizes_errors(
        {"DSV41_RFP2_FINAL_SIZES": "5120"}, (LANE, CH), CH, 1044480
    )  # (not between the lane and the step)
    assert PW.final_sizes_errors(
        {"DSV41_RFP2_FINAL_SIZES": "3072"}, (LANE, S3, CH), CH, 1044480 + 1024
    )  # (max_seq % 3072)


# ---- on: the backend's lists ---------------------------------------------------------------------------------------------------------------------
class FakeSizesP(T.FakeLaneP):
    """P built with PONE_P_SIZES=5120,1024,3072: as FakeLaneP, any of the sibling sizes"""

    SIBLINGS = (LANE, S3)

    def __init__(self, ft, owner, nl=T.NL):
        self._ft, self._lanes = ft, {}
        super().__init__(ft, owner, nl=nl)
        self.runtime.sizes = lambda: [CH, *sorted(self.SIBLINGS, reverse=True)]
        with self.as_size(S3):
            self.runtime.state(self.kv, 0)

    def as_size(self, size):
        @contextlib.contextmanager
        def ctx():
            c = int(size)
            if c == CH:
                yield self
                return
            assert c in self.SIBLINGS and self.runtime.cur == CH, "nested / unknown size"
            rt = self.runtime
            ln = self._lanes.setdefault(c, dict(kv=object(), model=T.FakeModelP(self._ft, rt.decoder), states={}))
            saved = (self.chunk, self.kv, self.model, rt.states)
            self.chunk, self.kv, self.model, rt.states, rt.cur = c, ln["kv"], ln["model"], ln["states"], c
            try:
                yield self
            finally:
                ln["states"] = rt.states
                self.chunk, self.kv, self.model, rt.states = saved
                rt.cur = CH

        return ctx()


def mk_sizes():
    ft = T.FT()
    m = T.FakeRel7(ft)
    p = FakeSizesP(ft, T.own_owner)
    st = T.FakeLaneStore(ft)
    tl = T.FakeTail(ft, store=st)
    p.runtime.expect_store, p.runtime.expect_tail = st, tl

    def payload(ids, lo, hi, size=CH):
        assert hi - lo <= size
        return ft.from_torch(T.torch.as_tensor(ids[lo:hi]), device=T._MD())

    scratch = ft.from_torch(T.torch.zeros(1, 1, 128, T.W), device=T._MD())
    be = PW.PoneBackend(
        m, p, st, tl, tt=ft, payload=payload, log=lambda s: None, carry=T.fake_select_carry(ft), snap_scratch=scratch
    )
    T._hooks(p)
    return ft, m, p, st, tl, be


def _on(env, apc=True):
    _served(env)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    env.setenv("PONE_P_TRACE_PIN", "1")
    if apc:
        env.setenv("DSV41_PONE_APC", "1")


# (the minimal 3072 key set, + each one's +fin: 18 keys. The 5 cold bodies of the brief minus +s0 / +s64: a span < 128 runs on the lane)
KEYS_3072 = [
    "zone_cold+out r0",
    "zone_p_cold+out r0",
    "zone_p_cold+out+pin r0",
    "zone_p@2560+out+pin r64",
    "zone_p@1024+out+pin r64",
    "zone_p@2048+out+pin r128",
    "zone_p@512+out+pin r128",
    "zone_p@1536+out+pin r0",
    "zone_p+out+pin r0",
]  # fmt: skip  (the six hit classes' +pin finals in szon_b4's served-ask order)


def test_size_lists_and_key_plan(env):
    _on(env)
    ft, m, p, st, tl, be = mk_sizes()
    assert be.sizes == (LANE, S3, CH) and be._added() == (S3,)
    assert be._size_requests() == (3072, 2560, 2600)
    assert all(be._request_size(0, n) == S3 for n in be._size_requests())
    cap = be._size_hits()
    assert cap == [
        (h, h + 2000) for h in (2560, 1024, 2048, 512, 1536, 3072)
    ]  # (every class's +pin final, by served asks)
    assert [(h % S3, h % 192) for h, _ in cap] == [(2560, 64), (1024, 64), (2048, 128), (512, 128), (1536, 0), (0, 0)]
    assert all(be._request_size(h, n) == S3 for h, n in cap)
    warm = be._size_hits(grid=512)
    assert sorted({h % S3 for h, _ in warm}) == list(range(0, S3, 512)) and set(cap) <= set(warm) and len(warm) == 12
    plan = be._size_key_plan(S3)
    assert plan == [f"{k.split()[0]}{f} {k.split()[1]}" for k in KEYS_3072 for f in ("", "+fin")] and len(plan) == 18
    # (the lane's and the main size's own lists move off 3072: the 5120 cold partial keys at 3624 / 3584, the lane trace list lane-only)
    assert be._trace_b_requests() == (3 * CH + 4000, 3 * CH + 3584, 2 * CH, 3624, 3584, CH, 1000, 512, 1024)
    assert all(be._request_size(0, n) == CH for n in be._trace_b_requests()[:6])
    assert be._warm_requests() == (3 * CH + 2560, 3584, 6000)
    assert all(n - h == 4000 and h > S3 for h, n in be._main_hits()) and all(
        be._request_size(h, n) == CH for h, n in be._main_hits()
    )
    env.delenv("DSV41_PONE_APC")  # (no APC: no tap, no pin keys)
    assert [k for k in be._size_key_plan(S3) if "pin" in k] == [] and len(be._size_key_plan(S3)) == 16
    env.setenv("PONE_P_TRACE_START_CLASS_SIZES", "1024")  # (no start classes at 3072: the aligned class only)
    assert be._size_hits() == [(3072, 5072)] and len(be._size_key_plan(S3)) == 6
    env.setenv("PONE_P_TRACE_B", "0")
    assert be._size_key_plan(S3) == []  # (no final keys at all without trace B)


def test_size_hit_classes_override(env, expect_error):
    _on(env)
    ft, m, p, st, tl, be = mk_sizes()
    env.setenv("DSV41_RFP2_SIZE_HIT_CLASSES", "2560/pin,0/nopin,2560/pin,512")
    assert be._size_hit_classes(S3) == [(2560, True), (0, False), (512, True)]
    assert be._size_hits() == [(2560, 4560), (3072, 5120), (512, 2512)]
    assert be._size_key_plan(S3)[6:] == [
        "zone_p@2560+out+pin r64", "zone_p@2560+out+pin+fin r64", "zone_p+out r0", "zone_p+out+fin r0",
        "zone_p@512+out+pin r128", "zone_p@512+out+pin+fin r128",
    ]  # fmt: skip
    env.setenv("DSV41_RFP2_SIZE_HIT_CLASSES", "1000/pin")
    with expect_error(ValueError, "512 grid"):
        be._size_hit_classes(S3)


def test_boot_warm_builds_every_3072_class(env, bringup_stub):
    _on(env, apc=False)  # (the fakes keep no window geometry for the APC halo reads: no tap / pin on CPU)
    ft, m, p, st, tl, be = mk_sizes()
    be.warm(0)
    calls = [(c["lo"], c["hi"], c["size"]) for c in p.runtime.calls]
    for n in be._size_requests():
        assert (0, n, S3) in calls
    for h, n in be._size_hits(grid=512):
        assert (h, n, S3) in calls and ("seed", S3, h) in p.hooks and ("carryB", S3, h, 20) in p.hooks
    s3 = [c for c in calls if c[2] == S3]
    assert all(hi - lo <= S3 for lo, hi, _ in s3)
    assert (0, 3624, CH) in calls and (0, 3584, CH) in calls  # (the main size's cold partial finals, moved off 3072)
    assert be.stats["size_hits"]["requests"] == 12 and not be.req and be.free_slots == [0]


class KeySet(T.FakeTraceSet):
    pass


def _capture(be, p, free=1000.0, dram=500.0):
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = KeySet(), False, {}
    seen = []
    orig = rt.prefill_chunk

    def chunk(*a, **k):
        seen.append((k["actual_start"], k["actual_end"], rt.cur, rt.ptrace_capture))
        return orig(*a, **k)

    rt.prefill_chunk = chunk
    be._trace_free_mib = lambda: free
    be._dram_free_mib = lambda: dram
    be.TRACE_REQUEST = CH + 2560
    be.capture_traces(7)
    return seen


def test_capture_pass_runs_the_3072_keys_after_main_hits(env, bringup_stub):
    _on(env, apc=False)
    ft, m, p, st, tl, be = mk_sizes()
    seen = _capture(be, p)
    s3 = [(lo, hi) for lo, hi, size, cap in seen if size == S3 and cap]
    want = [(0, n) for n in be._size_requests()] + be._size_hits()
    assert s3 == want  # (the hits' prefixes capture nothing: [0, 2048) / [0, 3072) at 3072 replay)
    last_main_hit = max(i for i, x in enumerate(seen) if (x[0], x[1]) in set(be._main_hits()))
    first_s3_capture = min(i for i, x in enumerate(seen) if x[2] == S3 and x[3])
    assert (
        be.stats["main_hits"]["requests"] == 4 and last_main_hit < first_s3_capture
    )  # (the hit keys first: the budget rule)
    assert p.runtime.ptraces.frozen
    sz = be.stats["size_traces"]
    assert sz["planned"] == {S3: 16} and sz["need_mib_bank"] == pytest.approx(
        16 * 0.773
    )  # (no APC: the 18 minus the 4 +pin pairs)


def test_capture_pass_fails_clearly_when_the_keys_do_not_fit(env, bringup_stub, expect_error):
    _on(env, apc=False)
    ft, m, p, st, tl, be = mk_sizes()
    with expect_error(RuntimeError, r"DSV41_RFP2_FINAL_SIZES=3072: 16 trace keys need 12\.4 MiB/bank.*short by 10\.4"):
        _capture(be, p, free=6.0, dram=80.0)
    assert p.runtime.ptraces.frozen  # (the pass still ends frozen)


def test_hits_fill_the_region_first_then_the_3072_keys_fail_the_boot(env, bringup_stub, expect_error):
    """the main size's hits take the region (their free_min stop as before); what is left cannot hold the 3072 keys: the boot fails,
    no 3072 key captured, every hit kept"""
    _on(env, apc=False)
    ft, m, p, st, tl, be = mk_sizes()
    with expect_error(RuntimeError, r"16 trace keys need 12\.4 MiB/bank .*has 9\.0 MiB/bank free.*short by 7\.4"):
        rt = p.runtime
        rt.ptraces, rt.ptrace_capture, rt.ptrace_why = KeySet(), False, {}
        seen = []
        orig = rt.prefill_chunk
        rt.prefill_chunk = lambda *a, **k: (
            seen.append((k["actual_start"], k["actual_end"], rt.cur, rt.ptrace_capture)),
            orig(*a, **k),
        )[1]
        be._trace_free_mib = lambda: 9.0 if "main_hits" in be.stats else 100.0
        be._dram_free_mib = lambda: 50.0
        be.TRACE_REQUEST = CH + 2560
        be.capture_traces(7)
    assert be.stats["main_hits"]["requests"] == 4 and rt.ptraces.frozen
    hits = set(be._main_hits())
    assert {(lo, hi) for lo, hi, size, cap in seen if cap and size == CH} >= hits
    assert not [
        x for x in seen if x[2] == S3 and x[3] and (x[0], x[1]) in set(be._size_hits())
    ]  # (no 3072 hit key captured)


def test_budget_check(expect_error):
    ok = PW.size_trace_budget({3072: 18}, trace_free_mib=20.0, dram_free_mib=80.0, margin_mib=4.0)
    assert ok["ok"] and ok["need"] == pytest.approx(18 * 0.773) and ok["short"] == 0
    bad = PW.size_trace_budget({3072: 18}, trace_free_mib=10.0, dram_free_mib=80.0, margin_mib=4.0)
    assert not bad["ok"] and bad["short"] == pytest.approx(18 * 0.773 - 6.0)
    assert "raise the trace region" in bad["msg"] and "free DRAM 80.0 MiB/bank holds it" in bad["msg"]
    worse = PW.size_trace_budget({3072: 18}, trace_free_mib=1.0, dram_free_mib=5.0, margin_mib=4.0)
    assert not worse["ok"] and "free DRAM 5.0 MiB/bank cannot hold" in worse["msg"]
    with expect_error(RuntimeError, "short by"):
        PW.check_size_trace_budget({3072: 18}, 1.0, 5.0, 4.0)
    unread = PW.size_trace_budget({3072: 18}, trace_free_mib=float("inf"), dram_free_mib=float("nan"), margin_mib=4.0)
    assert unread["ok"] and "not checked" in unread["msg"]
    assert (
        PW.key_mib(1024) == pytest.approx(0.40)
        and PW.key_mib(3072) == pytest.approx(0.773)  # (measured, sz_b8)
        and PW.key_mib(2048) == pytest.approx(0.52)
        and PW.key_mib(5120) == pytest.approx(0.885, abs=0.01)
    )
    assert PW.key_mib(3072, {"DSV41_RFP2_KEY_MIB": "0.7"}) == pytest.approx(0.7)
    two = PW.size_trace_budget({2048: 10, 3072: 18}, 100.0, 80.0, 4.0)
    assert two["need"] == pytest.approx(10 * 0.52 + 18 * 0.773)


def test_build_order_puts_the_added_sizes_last():
    from pf_two_node import p7_inproc

    assert p7_inproc.size_build_order([5120, 3072, 1024], {}) == [5120, 3072, 1024]
    assert p7_inproc.size_build_order([5120, 3072, 1024], {"DSV41_RFP2_FINAL_SIZES": "3072"}) == [5120, 1024, 3072]


def test_apc_catchup_runs_the_request_size(env):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA

    assert PA.catchup_sizes((LANE, S3, CH), S3) == (LANE, S3, CH)  # (off: every size, as before)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    assert PA.catchup_sizes((LANE, S3, CH), S3) == (S3,)


# ---- L1_SMALL: the third size's MoE words slab (szs_b4 [M]: 128 B a bank left after three 2304 B slabs, the APC's 16 B slots failed) -----
def test_l1_small_headroom_fails_early_with_the_fix(env, expect_error):
    ok, msg = PW.l1_small_headroom(
        128, l1_small_size=24576, slabs={5120: (1904, 2304), 1024: (1904, 2304), 3072: (1904, 2304)}
    )
    assert not ok and "128 B a bank free" in msg and "short by 384 B" in msg and "l1_small_size >= 24960" in msg
    assert "DSV41_RFP2_SIZE_WORDS_SLAB" in msg and "3072: (1904, 2304)" in msg
    assert PW.l1_small_headroom(2432, l1_small_size=24576)[0]  # (what a working two-size boot leaves there)
    assert PW.l1_small_headroom(None)[0]  # (unreadable: not checked)
    env.setenv("DSV41_RFP2_L1_SMALL_RESERVE", "100")
    assert PW.l1_small_headroom(128)[0]
    env.delenv("DSV41_RFP2_L1_SMALL_RESERVE")
    mem = {"l1_small": {"allocated": 24448, "free": 128}, "words_slabs": {3072: (1904, 2304)}}
    with expect_error(ValueError, r"short by 384 B.*l1_small_size >= 24960"):
        PW.check_l1_small_headroom(mem, l1_small_size=24576, log=lambda s: None)
    mem["l1_small"]["free"] = 512 + 128
    assert "fits" in PW.check_l1_small_headroom(mem, l1_small_size=24576, log=lambda s: None)


def test_added_size_words_slab(env, expect_error):
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

    assert MBA.added_size_words_slab(3072) is None  # (off: every block keeps the config's 2304 B)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    assert MBA.added_size_words_slab(3072) is None  # (no trim asked)
    env.setenv("DSV41_RFP2_SIZE_WORDS_SLAB", "1920")
    assert MBA.added_size_words_slab(3072) == 1920
    assert (
        MBA.added_size_words_slab(1024) is None and MBA.added_size_words_slab(5120) is None
    )  # (the lane and the main size as before)
    env.setenv("DSV41_RFP2_SIZE_WORDS_SLAB", "1000")
    with expect_error(ValueError, "multiple of 16"):
        MBA.added_size_words_slab(3072)
    # (auto: the largest use of the blocks built before it on the same mesh, the main size's and the lane's, rounded up to 16 B)
    mesh, other = object(), object()

    class Res:
        def __init__(self, used):
            self.words_slab_used, self.words_slab_capacity = used, 2304

    env.setenv("DSV41_RFP2_SIZE_WORDS_SLAB", "auto")
    env.setattr(MBA, "_BLOCKS", {})
    assert MBA.added_size_words_slab(3072, mesh=mesh) is None  # (nothing built yet: the default)
    MBA._BLOCKS.update({(id(mesh), 5120, 0, None): (mesh, Res(1890), None), (id(mesh), 1024, 0, None): (mesh, Res(1700), None),
                        (id(other), 5120, 0, None): (other, Res(2300), None)})  # fmt: skip
    assert MBA.added_size_words_slab(3072, mesh=mesh) == 1904 and MBA.words_slabs(mesh) == {
        5120: (1890, 2304),
        1024: (1700, 2304),
    }


def test_head_share_layout(env):
    """DSV41_RFP2_SIZE_HEAD_SHARE: the added size's MoE config takes the main (5120) block's planned head layout (headshare libs'
    MoEBlockConfig.head_* fields), so its _head_key equals the main block's and at_chunk shares the head weights"""
    import types as _t

    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

    mesh, other = object(), object()
    lay = _t.SimpleNamespace(engine_rows=8, row_tiles_per_core=1, row_chunks=5, k_step_tiles=5, engine_columns=9)
    seen = []

    def plan(res, dtypes, acc):
        seen.append(res)
        return _t.SimpleNamespace(planned=[_t.SimpleNamespace(layout=lay)], __bool__=lambda s: True)

    fake = _t.SimpleNamespace(plan_moe_head=plan)
    env.setattr(MBA, "_mb", lambda: fake)

    def blk(name):
        return _t.SimpleNamespace(resources=name, dtypes=None, accumulators=2)

    env.setattr(MBA, "_BLOCKS", {
        (id(mesh), 5120, 0, 0): (mesh, "r5120", blk("r5120")), (id(mesh), 1024, 0, 0): (mesh, "r1024", blk("r1024")),
        (id(other), 5120, 0, 0): (other, "o5120", blk("o5120")), (id(mesh), 5120, 0, 40): (mesh, "ring40", blk("ring40")),
    })  # fmt: skip
    assert MBA.head_share_layout(3072, mesh, 0, 0) is None  # (off)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    env.setenv("DSV41_RFP2_SIZE_HEAD_SHARE", "1")
    like = MBA.head_share_layout(3072, mesh, 0, 0)
    assert like == {
        "head_engine_rows": 8,
        "head_row_tiles_per_core": 1,
        "head_k_step_tiles": 5,
        "head_engine_columns": 9,
    }
    assert seen == ["r5120"]  # (the main block of this mesh, pieces and ring source)
    assert MBA.head_share_layout(1024, mesh, 0, 0) is None  # (the lane is not an added size)
    env.setenv("PONE_P_SIZES", "5120,1024,3072")
    env.setenv("DSV41_RFP2_LANE_HEAD_SHARE", "1")  # (separate flag: the lane on 5120's layout too)
    assert MBA.head_share_layout(1024, mesh, 0, 0) == like
    env.setenv("DSV41_RFP2_SIZE_HEAD_SHARE", "0")
    assert (
        MBA.head_share_layout(3072, mesh, 0, 0) is None and MBA.head_share_layout(1024, mesh, 0, 0) == like
    )  # (independent flags)
    assert MBA.head_share_layout(5120, mesh, 0, 0) is None  # (the main size itself: never)
    env.setenv("PONE_P_SIZES", "5120")
    assert MBA.head_share_layout(1024, mesh, 0, 0) is None  # (no lane)
    env.setenv("PONE_P_SIZES", "5120,1024,3072")
    env.setenv("DSV41_RFP2_LANE_HEAD_SHARE", "0")
    env.setenv("DSV41_RFP2_SIZE_HEAD_SHARE", "1")
    assert MBA.head_share_layout(3072, object(), 0, 0) is None  # (no main block on that mesh)

    class Cfg:
        chunk_tokens = 3072
        head_engine_rows = head_row_tiles_per_core = head_k_step_tiles = head_engine_columns = 0

    c = Cfg()
    assert MBA.apply_head_layout(c, like) and (c.head_engine_rows, c.head_k_step_tiles, c.head_engine_columns) == (
        8,
        5,
        9,
    )
    stock = _t.SimpleNamespace(chunk_tokens=3072)
    assert not MBA.apply_head_layout(stock, like) and not hasattr(stock, "head_k_step_tiles")  # (stock libs: unchanged)


def test_memprobe_size_breakdown():
    """P7_MEMPROBE: a sibling size's breakdown counts only the buffers it added (not the main model's, not one buffer twice through two
    wrappers) and reaches the MoE block's prepared head weights (nanobind objects without __dict__)"""
    from pf_two_node import p7_memprobe as MP

    class Tensor:
        __module__ = "ttnn.fake"

        def __init__(self, addr, rows):
            self.addr, self.padded_shape, self.dtype = addr, [1, 1, rows, 1024], "DataType.BFLOAT16"

        def storage_type(self):
            return "StorageType.DEVICE"

        def memory_config(self):
            return type("M", (), {"buffer_type": "BufferType.DRAM"})()

        def buffer_address(self):
            return self.addr

    class MoEHeadWeights:
        __slots__ = ("w", "w_router", "router_bias", "router_index")

    mib = lambda rows: rows * 1024 * 2 / MP.BANKS / 2**20  # noqa: E731
    main = {"blocks": [Tensor(1, 4096), Tensor(2, 4096)]}
    base = set()
    MP.breakdown({"main": main}, collect=base)
    hw = MoEHeadWeights()
    hw.w, hw.w_router, hw.router_bias, hw.router_index = Tensor(10, 2048), Tensor(11, 1024), None, None
    lane = {
        "model": {"shared_ref": main["blocks"][0], "own": Tensor(3, 4096), "own_again": Tensor(3, 4096), "head_w": hw}
    }
    bd = MP.breakdown({"main": main, "lane": lane}, exclude=set(base), collect=base)
    assert bd["total_mib_per_bank"] == round(mib(4096 + 2048 + 1024), 1) and bd["n_tensors"] == 3
    paths = sorted(p for _b, p, _k in bd["top"])
    assert (
        len(paths) == 3 and sum("head_w" in p for p in paths) == 2 and sum("own" in p for p in paths) == 1
    )  # (one of the two wrappers)
    again = MP.breakdown({"main": main, "lane": lane}, exclude=set(base), collect=base)
    assert again["total_mib_per_bank"] == 0  # (nothing new)


def test_head_share_needs_the_same_replica_slots(env):
    """DSV41_RFP_P_RC=1 (rel11n B=8): the P MoE blocks route into decode's replica slots and their head weights carry the replica LUT
    (prepare_moe_head_weights(replica_lut=)). Head sharing takes the main block's layout only from a main block with the same replica
    slots (the blocks' key's 5th element), and at_chunk shares only between blocks with the same slots and table (same_replicas). Every
    chunk size gets the main size's slots unless DSV41_RFP_P_RC_CHUNKS leaves it out (rel11n sets none)"""
    import types as _t

    import numpy as np

    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

    mesh = object()
    lay = _t.SimpleNamespace(engine_rows=8, row_tiles_per_core=1, row_chunks=5, k_step_tiles=5, engine_columns=9)
    env.setattr(
        MBA,
        "_mb",
        lambda: _t.SimpleNamespace(
            plan_moe_head=lambda r, d, a: _t.SimpleNamespace(planned=[_t.SimpleNamespace(layout=lay)])
        ),
    )
    blk = _t.SimpleNamespace(resources="r", dtypes=None, accumulators=2)
    env.setattr(MBA, "_BLOCKS", {(id(mesh), 5120, 0, 0, 2): (mesh, "r", blk)})  # (the main block with 2 replica slots)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    env.setenv("DSV41_RFP2_SIZE_HEAD_SHARE", "1")
    env.setenv("DSV41_RFP2_LANE_HEAD_SHARE", "1")
    env.setenv("PONE_P_SIZES", "5120,1024,3072")
    assert MBA.head_share_layout(3072, mesh, 0, 0, rc=2)["head_k_step_tiles"] == 5
    assert MBA.head_share_layout(1024, mesh, 0, 0, rc=2)["head_k_step_tiles"] == 5
    assert MBA.head_share_layout(3072, mesh, 0, 0, rc=0) is None  # (another slot count: no layout, no sharing)
    # (every chunk routes to the replicas under rel11n's settings; DSV41_RFP_P_RC_CHUNKS can leave sizes out)
    env.setenv("DSV41_RFP_P_RC", "1")
    assert MBA._rc_chunk_ok(3072) and MBA._rc_chunk_ok(1024) and MBA._rc_chunk_ok(5120)
    env.setenv("DSV41_RFP_P_RC_CHUNKS", "5120")
    assert not MBA._rc_chunk_ok(3072) and MBA._rc_chunk_ok(5120)
    rep = np.array([[3, 7], [1, 4]])
    assert (
        MBA.same_replicas(2, rep, 2, rep)
        and MBA.same_replicas(2, rep, 2, rep.copy())
        and MBA.same_replicas(0, None, 0, None)
    )
    assert not MBA.same_replicas(0, None, 2, rep) and not MBA.same_replicas(2, rep, 2, rep + 1)
