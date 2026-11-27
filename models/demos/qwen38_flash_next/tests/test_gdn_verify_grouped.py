# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The grouped GDN verify kernels (tt/fused/kernels/gdn_verify_grouped, QWEN38_GDN_VERIFY_GROUPED) on the host (the
Galaxy side: test_galaxy_gdn_verify, bitwise and timed). Checked here: every named arg a kernel reads is passed; the unit groups (one
(user, head) each, the slowest cores' two units in one group at the Galaxy's work split); the CB depths; the runtime
args; and a step-by-step model of the three kernels' circular-buffer traffic (their reserve / push / wait / pop
sequences in their loop order, with the host's page counts): no deadlock, compute and writer take every tile in the
order the reader and compute made it, and no state is packed over one a view still reads."""

import re
from types import SimpleNamespace

import pytest

from models.demos.qwen38_flash_next.tt.fused import gdn_verify as gv
from models.demos.qwen38_flash_next.tt.fused import program as fp

GRID = SimpleNamespace(x=12, y=10)  # the Galaxy chips' compute grid (as test_gdn_verify_program)
USERS, HEADS, K, V = 4, 12, 128, 128
KT, VT = K // fp.TILE, V // fp.TILE
KERNEL_DIR = fp.REPO_ROOT / fp.KERNEL_ROOT / f"{gv.NAME}_grouped"
NAMED_READ = re.compile(r'get_named_compile_time_arg_val\("([A-Za-z0-9_]+)"\)')


@pytest.mark.parametrize("kernel", ["reader", "compute", "writer"])
def test_every_named_arg_a_grouped_kernel_reads_is_passed(kernel):
    read = set(NAMED_READ.findall((KERNEL_DIR / f"{kernel}.cpp").read_text()))
    passed = gv.named_args(HEADS, KT, VT, USERS, tokens=4, slots=4, scale=K**-0.5, eps=1e-6, group=2)
    assert read and read <= set(passed), f"{kernel}.cpp reads {sorted(read - set(passed))}, not passed"


def test_the_slowest_cores_hold_one_group_of_two_units():
    work = fp.split_work(USERS * HEADS * VT, GRID)
    groups = [gv.unit_groups(w.start, w.count, VT) for w in work]
    assert all(size >= 1 for g in groups for _, size in g)
    assert sorted(u for w in work for u in range(w.start, w.start + w.count)) == list(range(USERS * HEADS * VT))
    for w, g in zip(work, groups):
        assert sum(size for _, size in g) == w.count
        for first, size in g:  # one (user, head) per group
            assert len({u // VT for u in range(first, first + size)}) == 1
        if w.count == 2:
            assert g == [(w.start, 2)], f"core {w.core} splits its two units"
    assert gv.most_grouped(work, VT) == 2
    # a split that starts mid-head: groups stop at the head boundary
    assert gv.unit_groups(3, 3, VT) == [(3, 1), (4, 2)]


def test_grouped_cb_depths_and_runtime_args():
    ungrouped, grouped = gv.cb_pages(KT), gv.cb_pages(KT, group=2)
    assert grouped["h"] == 2 * 2 * KT and grouped["hn"] == 3 * KT and grouped["v"] == 2 * 2
    assert {n: p for n, p in grouped.items() if n not in ("h", "hn", "v")} == {
        n: p for n, p in ungrouped.items() if n not in ("h", "hn", "v")
    }
    assert gv.cb_bytes(KT, group=2) < 1_400_000  # a Blackhole worker's L1, less the firmware's share
    work = fp.split_work(USERS * HEADS * VT, GRID)
    addresses = {n: 1000 + i for i, n in enumerate(("q", "k", "v", "g", "beta", "live", "ahead", "sel", "o"))}
    _, _, compute = gv.runtime_args(work, addresses, grouped=True)
    assert compute[3] == (work[3].core, [work[3].start, work[3].count])
    assert "0 start_unit   1 num_units" in (KERNEL_DIR / "compute.cpp").read_text()


# ---------------------------------------------------------------------------------------- CB traffic model
class _CB:
    """A circular buffer of `pages` pages: positions of reserved / pushed pages and what each holds."""

    def __init__(self, name, pages):
        self.name, self.pages = name, pages
        self.items = []  # (position, label), front first
        self.write = 0
        self.reserved = 0

    def free(self):
        return self.pages - len(self.items) - self.reserved


def _model(start, count, tokens, group):
    """The grouped reader, compute and writer of one core as generators of CB operations, in their loop order."""
    pages = gv.cb_pages(KT, group)
    pages.update(h32=pages["h"], hn32=pages["hn"])  # the second views of one buffer: its page count
    cbs = {
        n: _CB(n, pages[n]) for n in ("q", "k", "kc", "qc", "v", "g", "beta", "h", "h32", "hn", "hn32", "o", "h_out")
    }
    for n in ("kh", "qh", "bdelta", "scalars"):
        cbs[n] = _CB(n, 8)

    def reserve(cb, n):
        return ("reserve", cb, n)

    def push(cb, labels):
        return ("push", cb, labels)

    def wait(cb, n):
        return ("wait", cb, n)

    def pop(cb, n, expect=None):
        return ("pop", cb, n, expect)

    groups = gv.unit_groups(start, count, VT)

    def reader():
        for first, size in groups:
            yield reserve("h", size * KT)
            yield reserve("h32", size * KT)
            for t in range(tokens):
                for n in ("q", "k"):
                    yield reserve(n, KT)
                yield reserve("v", size)
                for n in ("kc", "qc", "g", "beta"):
                    yield reserve(n, KT if n in ("kc", "qc") else 1)
                if t == 0:
                    states = [("state", u, 0) for u in range(first, first + size) for _ in range(KT)]
                    yield push("h", states)
                    yield push("h32", states)
                for n in ("q", "k", "kc", "qc"):
                    yield push(n, [(n, first, t)] * KT)
                yield push("g", [("g", first, t)])
                yield push("beta", [("beta", first, t)])
                yield push("v", [("v", u, t) for u in range(first, first + size)])

    def compute():
        for first, size in groups:
            for t in range(tokens):
                state, state32 = ("h", "h32") if t == 0 else ("hn", "hn32")
                nxt = t + 1 < tokens
                for n in ("q", "k", "kc", "qc"):
                    yield wait(n, KT)
                yield pop("qc", KT)
                for n in ("g", "beta"):
                    yield wait(n, 1)
                yield reserve("scalars", 1)
                yield push("scalars", [("scalars", first, t)])
                yield pop("g", 1, ("g", first, t))
                yield pop("beta", 1, ("beta", first, t))
                for g in range(size):
                    u = first + g
                    yield wait(state, KT)
                    yield pop(state, KT, ("state", u, t))
                    yield wait("v", 1)
                    yield reserve("o", 1)
                    yield push("o", [("o", u, t)])
                    yield pop("v", 1, ("v", u, t))
                    yield wait(state32, KT)
                    yield reserve("h_out", KT)
                    if nxt:
                        yield reserve("hn", KT)
                        yield reserve("hn32", KT)
                    yield ("pack_check", state32)  # the new state's pages: none a view still reads
                    yield push("h_out", [("h_out", u, t)] * KT)
                    if nxt:
                        yield push("hn", [("state", u, t + 1)] * KT)
                        yield push("hn32", [("state", u, t + 1)] * KT)
                    yield pop(state32, KT, ("state", u, t))
                for n in ("q", "k", "kc"):
                    yield pop(n, KT, (n, first, t))
                yield pop("scalars", 1, ("scalars", first, t))

    def writer():
        for first, size in groups:
            for t in range(tokens):
                for u in range(first, first + size):
                    yield wait("o", 1)
                    yield wait("h_out", KT)
                    yield pop("o", 1, ("o", u, t))
                    yield pop("h_out", KT, ("h_out", u, t))

    return cbs, {"reader": reader(), "compute": compute(), "writer": writer()}


def _run(cbs, kernels):
    """Round-robin until every kernel is done; a full round in which nothing moves is a deadlock."""
    pending = {name: next(gen, None) for name, gen in kernels.items()}
    while any(op is not None for op in pending.values()):
        moved = False
        for name, op in pending.items():
            if op is None:
                continue
            kind, cb = op[0], cbs[op[1]]
            if kind == "reserve":
                if cb.free() < op[2]:
                    continue
                cb.reserved += op[2]
            elif kind == "push":
                labels = op[2]
                assert cb.reserved >= len(labels), f"{name}: push of unreserved pages on {cb.name}"
                for p, label in zip(((cb.write + i) % cb.pages for i in range(len(labels))), labels):
                    cb.items.append((p, label))
                cb.write = (cb.write + len(labels)) % cb.pages
                cb.reserved -= len(labels)
            elif kind == "wait":
                if len(cb.items) < op[2]:
                    continue
            elif kind == "pop":
                n, expect = op[2], op[3]
                assert len(cb.items) >= n, f"{name}: pop of {n} from {cb.name} holding {len(cb.items)}"
                taken = cb.items[:n]
                if expect is not None:
                    assert all(label == expect for _, label in taken), f"{name} took {taken[0][1]}, wants {expect}"
                del cb.items[:n]
            elif kind == "pack_check":
                # hn / hn32 are one buffer: the pages reserved for the new state hold nothing either view still has
                hn, hn32 = cbs["hn"], cbs["hn32"]
                new = {(hn.write + i) % hn.pages for i in range(hn.reserved)}
                held = {p for p, _ in hn32.items} | {p for p, _ in hn.items}
                assert not new & held, f"a new state packed over pages {sorted(new & held)} still held"
            pending[name] = next(kernels[name], None)
            moved = True
        assert moved, f"deadlock: {pending}"
    for cb in cbs.values():
        assert not cb.items and not cb.reserved, f"{cb.name} left {cb.items[:2]}"


@pytest.mark.parametrize("tokens", [1, 2, 4, 5])
@pytest.mark.parametrize("start, count", [(0, 2), (6, 2), (164, 1), (2, 6), (3, 3)])
def test_the_grouped_kernels_cb_traffic(start, count, tokens):
    group = max(size for _, size in gv.unit_groups(start, count, VT))
    cbs, kernels = _model(start, count, tokens, group)
    _run(cbs, kernels)
