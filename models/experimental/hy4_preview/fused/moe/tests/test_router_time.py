# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip: where the router phase and the tail of the expert phase go, variant by variant (fused/moe/program.py).

    HY4_MOCK=1 run_in_ktree.sh mlpt_rt_mock <this file>
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mlpt_rt_<variant> <this file> -x -k <variant>

The chip program of tests/test_latency.py (router on the chip with the crafted weight, union of UNION + the shared
expert, rectangular placement, zero expert weights: the reads and the matmuls are the same) built with the timing
words and, per variant, the options of VARIANTS. One trace of one call; SINGLES blocking replays with the words read
after each, then the traced latency (20 replays back to back, one synchronize, best of 3 rounds).
Per variant:
  hub        x sent, scores in, release sent (us after the hub's start): min / median / max over the replays
  experts    after the release: the latest gate|up core, every finisher's end, the latest down core
  finishers  ("fin_prof" probe) per finisher where its loop's time went: multicast of activation tiles (the wait for
             the command buffers included), waiting for partial sums, waiting for compute; for the replays whose
             last finisher is the latest, that finisher's split
  picks      the crafted rows' picks (not with "noread", whose scores mean nothing)
Log lines start with HY4_MLPT."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests.test_latency import crafted
from models.experimental.hy4_preview.fused.moe.tests.test_rate import CYCLE_NS, TRACE_REGION
from models.experimental.hy4_preview.fused.moe.tests.test_routed import FID, FID_KW

E = 256
UNION = int(os.environ.get("HY4_MLPT_UNION", "48"))
SINGLES = int(os.environ.get("HY4_MLPT_SINGLES", "24"))
# variant -> (RoutedExperts options, the picks are meaningful)
VARIANTS = {
    "base": ({}, True),
    "noread": (dict(probes=("router_noread",)), False),  # measurement only: the scores without the weight stream
    "launch": (dict(stream_rt=True, bias_rt=True), True),
    "mask": (dict(row_mask=True), True),
    # the finishers' multicasts one by one ("events" probe), with 6, 3, 2 and 1 finisher cores
    "ev6": (dict(probes=("events",)), True),
    "ev3": (dict(probes=("events",), finishers=3, max_slots=49), True),
    "ev2": (dict(probes=("events",), finishers=2, max_slots=49), True),
    "ev1": (dict(probes=("events",), finishers=1, max_slots=49), True),
    # the finishers' counters by a multicast write instead of a multicast atomic increment
    "fcw": (dict(probes=("events",), fin_count="write"), True),
    "fcwf": (dict(probes=("events",), fin_count="write_flush"), True),
    "fcaf": (dict(probes=("events",), fin_count="atomic_flush"), True),
    "relay": (dict(probes=("events",), fin_count="relay"), True),
    "relay_noev": (dict(fin_count="relay"), True),
    # the router's matmul through hifi_mm
    "hifi4": (dict(router_mm="hifi4"), True),
    "plain4": (dict(router_mm="hifi4_plain"), True),
    "hifi4_noread": (dict(router_mm="hifi4", probes=("router_noread",)), False),
    "fcw_hifi4": (dict(fin_count="write", router_mm="hifi4"), True),
    # the router, step by step: stamps on its cores; the matmul; the weights buffered before x; the rows on the cores
    "rbase": (dict(probes=("router_stamps",)), True),
    "rplain": (dict(probes=("router_stamps",), router_mm="hifi4_plain"), True),
    "rpre192b": (dict(probes=("router_stamps",), router_mm="hifi4_plain", router_prefetch=192), True),
    "rpre144": (dict(probes=("router_stamps",), router_mm="hifi4_plain", router_prefetch=144), True),
    "rrows": (dict(probes=("router_stamps",), router_mm="hifi4_plain", router_rows=True), True),
    "rall": (dict(probes=("router_stamps",), router_mm="hifi4_plain", router_prefetch=144, router_rows=True), True),
    "rall_launch": (
        dict(
            probes=("router_stamps",),
            router_mm="hifi4_plain",
            router_prefetch=144,
            router_rows=True,
            stream_rt=True,
            bias_rt=True,
            row_mask=True,
        ),
        True,
    ),
}
VARIANTS["rsplit144"] = (dict(probes=("router_stamps",), router_mm="hifi4", router_prefetch=144), True)
VARIANTS["rcut2"] = (
    dict(probes=("router_stamps",), router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True),
    True,
)
VARIANTS["rstream"] = (
    dict(probes=("router_stamps", "stream_stamps"), router_mm="hifi4_plain", router_prefetch=144),
    True,
)
# x late (the hub waits 60 us before it sends x): the router cores' readers are parked on a full ring when x comes
VARIANTS["late1"] = (dict(probes=("router_stamps", "late_x"), router_mm="hifi4_plain", router_prefetch=144), True)
VARIANTS["late_all"] = (
    dict(probes=("router_stamps", "late_x"), router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True,
         fin_count="relay", row_mask=True),
    True,
)  # fmt: skip
# every option of the layer program's "all" set on one chip (run it with HY4_MOE_FIDELITY=p02: the layer's setting)
VARIANTS["allopt"] = (
    dict(probes=("router_stamps",), router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True,
         fin_count="relay", row_mask=True),
    True,
)  # fmt: skip
# the bisect of the stall of the whole option set (allopt times out at its first launch, custom_mm and p02 alike)
_ROUTER = dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True)
VARIANTS["b2a"] = (dict(_ROUTER, fin_count="relay"), True)  # relay with the router set, no mask, no router stamps
VARIANTS["b2b"] = (dict(_ROUTER, row_mask=True), True)  # the mask with the router set, no relay
VARIANTS["b2c"] = (
    dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, fin_count="relay"),
    True,
)  # b2a without cut2
VARIANTS["b2d"] = (
    dict(router_rows=True, router_cut2=True, fin_count="relay"),
    True,
)  # relay + rows + cut2, standard matmul, no prefetch
DRAIN = dict(probes=("end_marks",), router_mm="hifi4_plain", router_prefetch=144, router_rows=True)
STALL_US = 5.0  # a multicast that took longer than this to issue is a stall


def us(cycles):
    return (int(cycles) & 0xFFFFFFFF) * CYCLE_NS / 1e3


def mmm(values):
    v = sorted(values)
    return f"{v[0]:.1f} / {v[len(v) // 2]:.1f} / {v[-1]:.1f}"


def build(device, variant, extra=None):
    kwargs, _ = VARIANTS[variant]
    kwargs = dict(kwargs)
    probes = tuple(kwargs.pop("probes", ())) + ("fin_prof",)
    kwargs.update(extra or {})
    sh = L.tp_share(32)
    op = RoutedExperts(
        device, sh, router=True, num_experts=E, n_plain=1, plain_id0=E, plain_terms=2, router_candidates=True,
        mode="rect", down_per_bank=4, defines=[("HY4_TIMING", "1")], probes=probes, **kwargs, **FID_KW,
    )  # fmt: skip
    rows = lambda stride: 64 if MOCK else (E + 2) * stride // L.BFP4_TILE_BYTES * L.TILE
    w_gu = L.to_device_stream(device, torch.zeros(rows(sh.gate_up_stride), 256))
    w_dn = L.to_device_stream(device, torch.zeros(rows(sh.down_stride), 256))
    op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
    return op, w_gu, w_dn


def one_sample(op):
    t = op.read_timing()
    end = lambda cores: max(us(c[3]) for c in cores)
    return {
        "hub": [us(v) for v in t["hub"]],
        "gate_up": max(end(v) for v in t["gate_up"].values()),
        "finish": [us(c[3]) for c in t["finish"]],
        "finish_first": [us(c[2]) for c in t["finish"]],
        "router": [(us(c[2]), us(c[3])) for c in t["router"]],
        "steps": (
            [[us(v) for v in core] for core in op.read_router_steps()]
            if op.router_rows and "router_stamps" in op.probes
            else None
        ),
        "stream": (
            [[v * CYCLE_NS / 1e3 for v in core] for core in op.read_stream_steps()]
            if "stream_stamps" in op.probes
            else None
        ),
        "relay": (t["relay"][0], us(t["relay"][1]), t["relay"][2], t["relay"][3]),
        "down": max(end(v) for v in t["down"].values()),
        "prof": [(us(a), us(b), us(c), n, k) for a, b, c, n, k in op.read_fin_prof()],
        "events": events(op) if "events" in op.probes else None,
    }


def events(op):
    ev = op.read_events()
    return {
        "dumped": ev["dumped"],
        "down_check": ev["down_check"],
        "meta_l1": ev["meta_l1"],
        "finish": [[(us(a), us(b), us(c), k) for a, b, c, k in f] for f in ev["finish"]],
        "gate_up": {b: [[(us(a), us(c)) for a, c in core] for core in cores] for b, cores in ev["gate_up"].items()},
    }


def report_events(label, samples):
    """Every multicast that took more than STALL_US to issue: which finisher, which of its multicasts, in which half
    (the write of the tiles: ready -> write issued; the counter increment: write issued -> increment issued), when,
    for how long, and what the other cores did meanwhile (multicasts the other finishers issued inside the window,
    hand-overs the gate|up cores completed inside it)."""
    stalls, clean = [], 0
    for i, s in enumerate(samples):
        fin = s["events"]["finish"]
        gu = [h for cores in s["events"]["gate_up"].values() for core in cores for h in core]
        found = False
        for f, evs in enumerate(fin):
            for n, (ready, write, inc, k) in enumerate(evs):
                for half, t0, t1 in (("write", ready, write), ("inc", write, inc)):
                    if t1 - t0 > STALL_US:
                        found = True
                        others = sum(
                            1
                            for g, e in enumerate(fin)
                            if g != f
                            for (_, w2, i2, _) in e
                            if t0 < w2 < t1 or t0 < i2 < t1
                        )
                        hand = sum(1 for (_, done) in gu if t0 < done < t1)
                        stalls.append((i, f, n, half, t0, t1 - t0, others, hand, len(evs)))
        clean += not found
    durations = sorted(round(v[5], 1) for v in stalls)
    logger.info(
        f"HY4_MLPT {label} multicast stalls over {len(samples)} replays: {len(stalls)} multicasts took more than {STALL_US} us "
        f"to issue ({clean} replays without one); durations (us) {durations}"
    )
    logger.info(
        f"HY4_MLPT {label} each stall (replay, finisher, its n-th multicast of N, half, start us after the release, us, "
        f"multicasts the other finishers issued inside it, gate|up hand-overs completed inside it): "
        + " | ".join(
            f"#{i} f{f} {n}/{N} {half} at {t0:.1f} for {d:.1f}: {o} multicasts, {h} hand-overs"
            for i, f, n, half, t0, d, o, h, N in stalls
        )
    )
    normal = sorted(
        t1 - t0 for s in samples for e in s["events"]["finish"] for (t0, w, t1, _) in e if t1 - t0 <= STALL_US
    )
    if normal:
        logger.info(
            f"HY4_MLPT {label} a multicast without a stall (ready -> both issued): min {normal[0]:.2f} median "
            f"{normal[len(normal) // 2]:.2f} max {normal[-1]:.2f} us over {len(normal)}; batches of slots: "
            f"{sorted({k for s in samples for e in s['events']['finish'] for (_, _, _, k) in e})}"
        )


def report(label, samples):
    hub = list(zip(*[s["hub"] for s in samples]))
    logger.info(
        f"HY4_MLPT {label} hub, us after its start (min / median / max over {len(samples)} replays): x sent {mmm(hub[0])}; "
        f"scores in {mmm(hub[1])}; release sent {mmm(hub[2])}; scores phase {mmm([b - a for a, b in zip(hub[0], hub[1])])}; "
        f"software after the scores {mmm([c - b for b, c in zip(hub[1], hub[2])])}"
    )
    if any(v[1] for v in samples[0]["router"]):  # probe "router_stamps"
        logger.info(
            f"HY4_MLPT {label} router cores, us after they saw x: score tile packed (the latest core) "
            f"{mmm([max(v[0] for v in s['router']) for s in samples])}; their end (the latest core) "
            f"{mmm([max(v[1] for v in s['router']) for s in samples])}"
        )
    if samples[0]["relay"][0]:  # fin_count="relay": the hub's forwards
        logger.info(
            f"HY4_MLPT {label} the hub's forwards (tiles and counter of a finisher's new slots, both multicasts issued): "
            f"{min(s['relay'][0] for s in samples)}..{max(s['relay'][0] for s in samples)} a launch, the longest of a "
            f"launch {mmm([s['relay'][1] for s in samples])} us, over 5 us: {sum(s['relay'][2] for s in samples)} in all, "
            f"at most {max(s['relay'][3] for s in samples)} slots in one"
        )
    if samples[0].get("stream"):
        logger.info(
            f"HY4_MLPT {label} router cores' weight stream, us after the core saw x (min / median / max over cores and "
            f"replays): the reader's last block pushed {mmm([core[0] for s in samples for core in s['stream']])}; every "
            f"block taken by compute {mmm([core[1] for s in samples for core in s['stream']])}"
        )
    if samples[0].get("steps"):
        names = ("the bias in hand", "lists cut and sent", "the other columns' lists in", "the row's result sent")
        logger.info(
            f"HY4_MLPT {label} router cores' steps, us after they saw x (the latest core; min / median / max): "
            + "; ".join(
                f"{name} {mmm([max(core[i] for core in s['steps']) for s in samples])}" for i, name in enumerate(names)
            )
        )
    last = [max(s["finish"]) for s in samples]
    logger.info(
        f"HY4_MLPT {label} experts, us after the release: latest gate|up core {mmm([s['gate_up'] for s in samples])}; the "
        f"first finisher to end {mmm([min(s['finish']) for s in samples])}; the last finisher {mmm(last)}; latest down "
        f"core {mmm([s['down'] for s in samples])}; whole chip program (hub start to the last down core) "
        f"{mmm([s['hub'][2] + s['down'] for s in samples])}"
    )
    nf = len(samples[0]["finish"])
    per = []
    for f in range(nf):
        p = [s["prof"][f] for s in samples]
        per.append(
            f"f{f}: end {mmm([s['finish'][f] for s in samples])}, multicast {mmm([v[0] for v in p])}, partials "
            f"{mmm([v[1] for v in p])}, compute {mmm([v[2] for v in p])}, multicasts {min(v[3] for v in p)}..{max(v[3] for v in p)} "
            f"(largest {max(v[4] for v in p)} slots)"
        )
    logger.info(f"HY4_MLPT {label} finishers (us; min / median / max): " + "; ".join(per))
    rows = []
    for i, s in enumerate(samples):
        f = s["finish"].index(max(s["finish"]))
        a, b, c, n, k = s["prof"][f]
        rows.append(
            f"#{i} f{f} first {s['finish_first'][f]:.0f} end {s['finish'][f]:.0f}: multicast {a:.0f} partials {b:.0f} compute {c:.0f} in {n} multicasts"
        )
    logger.info(f"HY4_MLPT {label} the last finisher of each replay: " + " | ".join(rows))
    return last


# the variants that stall a chip (row_mask together with router_cut2): built only for the run that looks for the cause
STALLS = {name for name, (kw, _) in VARIANTS.items() if kw.get("row_mask") and kw.get("router_cut2")}


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_router_time(device, variant):
    if variant in STALLS and os.environ.get("HY4_MOE_ALLOW_MASK_CUT2") != "1":
        pytest.skip(
            "row_mask with router_cut2 stalls a chip (fused/moe/README.md); HY4_MOE_ALLOW_MASK_CUT2=1 to run it"
        )
    op, w_gu, w_dn = build(device, variant)
    _, checked = VARIANTS[variant]
    x, picks = crafted(UNION)
    op.set_x(x)
    run = lambda: op(w_gu, w_dn)
    run()
    if MOCK:
        if "events" in op.probes:
            op.dump_counters()
        return
    ttnn.synchronize_device(device)

    def check(where):
        _, status = op.read_output()
        assert status[1:6] == [0, 0, 0, 0, 0], f"{variant} {where}: a core timed out: {[hex(v) for v in status[:6]]}"
        if checked:
            _, ids, _ = op.read_router()
            assert all(
                sorted(ids[r].tolist()) == picks[r] for r in range(L.ROWS)
            ), f"{variant} {where}: picks {ids.tolist()}"

    check("first run")
    counted = "events" in op.probes
    if counted:
        op.dump_counters()  # (compiled before the trace; its first run)
        op.clear_events()
        ttnn.synchronize_device(device)
    expected = op.expected_counters(UNION + 1)

    def counters(where):
        """The finishers' delivery counters after a launch: on every core of the grid (counter_dump.cpp) their
        expected totals; on the down cores, over every launch since the start, never a value lower than the one
        before and never another total at the end."""
        op.dump_counters()
        ttnn.synchronize_device(device)
        ev = op.read_events()
        assert all(
            v is not None for v in ev["dumped"].values()
        ), f"{variant} {where}: the dump did not run on every core"
        assert {v[0] for v in ev["dumped"].values()} == set(
            ev["meta_l1"]
        ), f"{variant} {where}: the meta page is elsewhere in the dump program"
        # (with the atomic increment a finisher's multicast does not reach the finisher itself: its own copy stays 0)
        own = {(c.x, c.y): f for f, c in enumerate(op.fin)} if op.fin_count.startswith("atomic") else {}
        want = lambda c: [0 if own.get(c) == f else v for f, v in enumerate(expected)]
        wrong = {c: v[1] for c, v in ev["dumped"].items() if v[1] != want(c)}
        assert not wrong, f"{variant} {where}: delivery counters {wrong}, expected {expected}"
        bad = {c: v for c, v in ev["down_check"].items() if v[0] or v[1] or v[4] != expected}
        assert not bad, f"{variant} {where}: a down core saw a counter go backwards or end elsewhere: {bad}"
        launches = {v[2] for v in ev["down_check"].values()}
        assert len(launches) == 1, launches
        if op.fin_count == "relay":
            # the hub forwarded every tile once: per finisher the tiles it multicast in this launch and, summed over
            # every launch since the start, exactly the finisher's slots x P (from the byte counts of its multicasts)
            r = ev["relay"]
            assert (
                r["tiles"] == expected
            ), f"{variant} {where}: the hub forwarded {r['tiles']} tiles, expected {expected}"
            assert r["total"] == [
                v * r["launches"] for v in expected
            ], f"{variant} {where}: over {r['launches']} launches {r['total']}"
            assert all(1 <= n <= e // op.share.P for n, e in zip(r["forwards"], expected)), r["forwards"]
            relay_seen.append((r["launches"], sum(r["forwards"])))
        return len(ev["dumped"]), len(ev["down_check"]), launches.pop(), sum(v[3] for v in ev["down_check"].values())

    relay_seen = []
    trace_id, _ = tracing.capture(device, run)
    samples = []
    checked = None
    try:
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        if counted:
            counters("first replay")
        for n in range(SINGLES):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
            samples.append(one_sample(op))
            if counted:
                checked = counters(f"single replay {n}")
        rounds = []
        for n in range(3):
            rounds.append(tracing.replay_ms(device, trace_id, 20) * 1e3)
            if counted:
                checked = counters(f"after round {n} of 20 replays")
    finally:
        ttnn.release_trace(device, trace_id)
    check("after the replays")
    if counted:
        logger.info(
            f"HY4_MLPT chip {variant} delivery counters: after every single replay and every round of 20 the {checked[0]} "
            f"cores of the grid hold {expected} (the dump program's read); the {checked[1]} down cores, over {checked[2]} "
            f"launches, {checked[3]} counter totals checked at the end of a launch: none seen lower than before, none "
            f"at another value"
        )
        if relay_seen:
            logger.info(
                f"HY4_MLPT chip {variant} relay: the hub multicast every finisher's tiles exactly once in each of its "
                f"{relay_seen[-1][0]} launches since the start ({expected} tiles per launch by its own byte counts, the sums "
                f"over the launches equal); {min(v[1] for v in relay_seen)}..{max(v[1] for v in relay_seen)} forwards a "
                f"launch; status word ST_HUB 0 throughout"
            )
    label = f"chip {variant} U={UNION} [{FID}]"
    logger.info(
        f"HY4_MLPT {label} traced, 20 replays back to back: {min(rounds):.1f} us per replay (rounds {[round(v, 1) for v in rounds]})"
    )
    report(label, samples)
    if samples[0]["events"] is not None:
        report_events(label, samples)
        torch.save(samples, f"/mnt/data/zni/hy4/logs/mlpt_hist/events_{variant}.pt")


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
def test_router_drain(device):
    """The error path of router_prefetch, on purpose: a launch whose hub does not send the router cores their start
    word (probe "no_start"). Their bounded wait runs out; they must say so in the status words, their readers must
    still have streamed every block and their compute kernels must have taken every block without a matmul (the
    end marks of both, on all 8 cores), the program must end (the expert cores, whose wait for the release has the
    same bound, end with "no release" and an empty work list), and after the host has cleared the hand-over words
    the next normal launch of the same object must give the picks and the output of the launch before it.
    Run it alone, last of the router cases, with the one-chip compute health test after it."""
    sh = L.tp_share(32)
    kwargs = dict(DRAIN)
    probes = tuple(kwargs.pop("probes"))
    op = RoutedExperts(
        device, sh, router=True, num_experts=E, n_plain=1, plain_id0=E, plain_terms=2, router_candidates=True,
        mode="rect", down_per_bank=4, probes=probes, **kwargs, **FID_KW,
    )  # fmt: skip
    rows = lambda stride: 64 if MOCK else (E + 2) * stride // L.BFP4_TILE_BYTES * L.TILE
    w_gu = L.to_device_stream(device, torch.zeros(rows(sh.gate_up_stride), 256))
    w_dn = L.to_device_stream(device, torch.zeros(rows(sh.down_stride), 256))
    op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
    x, picks = crafted(UNION)
    op.set_x(x)
    blocks = L.K_TILES // 16
    normal = [(0xE0D00000 | blocks, 0xE0D20000 | L.K_TILES)] * 8
    drained = [(0xE0D00000 | blocks, 0xE0D10000 | L.K_TILES)] * 8

    def launch(label, want_marks, clean):
        op(w_gu, w_dn)
        if MOCK:
            return None
        ttnn.synchronize_device(device)
        out, status = op.read_output()
        _, ids, weights = op.read_router()
        marks = op.read_end_marks()
        logger.info(
            f"HY4_MLPT router drain {label}: status {[hex(v) for v in status[:6]]}; end marks of the 8 router cores "
            f"(reader, compute) {[(hex(a), hex(b)) for a, b in marks]}"
        )
        assert marks == want_marks, f"{label}: end marks {marks}"
        if clean:
            assert status[1:6] == [0, 0, 0, 0, 0], f"{label}: {[hex(v) for v in status[:6]]}"
            assert all(sorted(ids[r].tolist()) == picks[r] for r in range(L.ROWS)), f"{label}: picks {ids.tolist()}"
        else:
            # the router cores say that their start word never came (code 7). The expert cores' own bounded wait
            # for the hub's release has the same limit and started at launch too, so it runs out while the hub
            # still waits for the router cores: they report code 1 (no release) and end with an empty work list
            # (first run of this test, log mlpt_rt_drain). The hub itself could send everything.
            codes = [v & 0xFFFF for v in status[1:5]]
            assert (
                codes[3] == 7
            ), f"{label}: the router cores gave up without their status: {[hex(v) for v in status[:6]]}"
            assert all(c in (0, 1) for c in codes[:3]) and status[5] == 0, f"{label}: {[hex(v) for v in status[:6]]}"
        return out, ids, weights

    first = launch("normal launch before", normal, True)
    op.probes = probes + ("no_start",)
    launch("launch without the start word", drained, False)
    op.probes = probes
    op.reset_sync()  # (a launch that reported: the host clears the hand-over words, as after any timeout)
    after = launch("normal launch after", normal, True)
    again = launch("second normal launch after", normal, True)
    if MOCK:
        return
    for name, got in (("after", after), ("second after", again)):
        assert torch.equal(got[1], first[1]) and torch.equal(
            got[2], first[2]
        ), f"{name}: picks or weights differ from the launch before"
        assert torch.equal(got[0], first[0]), f"{name}: the output differs from the launch before"
    logger.info(
        "HY4_MLPT router drain: the two normal launches after it give the picks, weights and output of the one before, bit for bit"
    )


def test_relay_given(device):
    """fin_count="relay" in the given-routing form (hub.cpp: layer 0's dense FFN and the expert-only tests use it):
    the output for a host-given union against the same program with the finishers multicasting themselves, bit for
    bit, with random weights; then two plain slots of two terms (the dense FFN's kind)."""
    from models.experimental.hy4_preview.fused.moe.tests.test_routed import random_routing, random_share_weights

    sh = L.tp_share(32)
    n_exp = 24
    gate, up, down = random_share_weights(sh, n_exp)
    w_gu = L.to_device_stream(device, L.gate_up_stream(gate, up, sh))
    w_dn = L.to_device_stream(device, L.down_stream(down, sh))
    x = torch.randn(L.ROWS, L.HIDDEN, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16).float()
    outs = {}
    for name, kw in (("atomic", {}), ("relay", dict(fin_count="relay"))):
        op = RoutedExperts(device, sh, mode="rect", down_per_bank=4, plain_terms=2, **kw, **FID_KW)
        for case, (U, n_plain) in (("routed", (16, 0)), ("plain", (4, 2))):
            ids, weights = random_routing(n_exp, U, seed=U)
            if (
                n_plain
            ):  # a plain slot's two terms are consecutive stream entries: even ids, the next one its second term
                ids = [2 * i for i in range(U)]
            op.set_inputs(x, ids, weights, n_plain=n_plain)
            op(w_gu, w_dn)
            if MOCK:
                continue
            out, status = op.read_output()
            assert status[1:6] == [0, 0, 0, 0, 0], f"{name} {case}: a core timed out: {[hex(v) for v in status[:6]]}"
            outs[(name, case)] = out
    if MOCK:
        return
    for case in ("routed", "plain"):
        a, b = outs[("atomic", case)], outs[("relay", case)]
        logger.info(
            f"HY4_MLPT relay given-routing {case} [{FID}]: output against the finishers' own multicasts max_abs="
            f"{(a - b).abs().max().item():.3e} (rms {a.pow(2).mean().sqrt().item():.3e})"
        )
        assert torch.equal(a, b), f"{case}: the relay's output differs"
