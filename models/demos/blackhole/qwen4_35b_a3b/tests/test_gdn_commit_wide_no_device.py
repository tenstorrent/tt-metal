# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-B1 host checks (no device): the wide commit kernel's arithmetic (``tests/gdn_commit_wide_model.py``) against ``wide.reference_advance`` for every W in 2..8 and adv word, kernel-source constants, and the mock-device
JIT compile + plan check (own process).

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml nice -n 19 taskset -c 12-15 python -m pytest --confcutdir=<tests dir> tests/test_gdn_commit_wide_no_device.py
"""

import os
import re
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_commit_model as M
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_commit_wide_model as WM
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import wide as gw

KERNEL = Path(gw.__file__).parent / "kernels" / "commit_wide.cpp"
LAYERS, CORES = 2, 7


def _build(rows, W, seed):
    """Random layers: stacked ring pages [layers, W + 3, PAGES, 2048], snapshot pages, state pages (random bytes) + the logical views the oracle takes."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    seqs = [[torch.randn(rows, gw.QKV_WIDTH, generator=gen).bfloat16() for _ in range(W + 3)] for _ in range(LAYERS)]
    stack = np.stack([np.stack([M.to_pages(x) for x in seq]) for seq in seqs])
    snaps = rng.integers(0, 256, size=(LAYERS, rows * (W - 1) * gw.HEADS * gw.ITEM_TILES, gw.FP32_TILE), dtype=np.uint8)
    state = rng.integers(0, 256, size=(LAYERS, gw.HEADS * rows * gw.ITEM_TILES, gw.FP32_TILE), dtype=np.uint8)
    return seqs, stack, snaps, state


def _views(seqs, snaps, state, rows, W):
    item = gw.ITEM_BYTES
    return [
        dict(
            seq=seqs[i],
            snaps=torch.from_numpy(snaps[i].reshape(rows, W - 1, gw.HEADS, item).copy()),
            state=torch.from_numpy(state[i].reshape(gw.HEADS, rows, item).copy()),
        )
        for i in range(LAYERS)
    ]


def _check(rows, W, words, seed=0, chunk=16384, mutant=None):
    seqs, stack, snaps, state = _build(rows, W, seed)
    want = gw.reference_advance(_views(seqs, snaps, state, rows, W), [C.kernel_adv(w, W) for w in words], W)
    st, sn = stack.copy(), snaps
    ste = state.copy()
    WM.simulate_ring(st, words, rows, W, LAYERS, CORES, seed, mutant)
    WM.simulate_state(ste, sn, words, rows, W, LAYERS, CORES, chunk, seed, mutant)
    bad = []
    for i in range(LAYERS):
        for d, name in enumerate("abc"):
            if not torch.equal(M.from_pages(st[i, d], rows), want[i][name]):
                bad.append(f"layer{i}.{name}")
        if not np.array_equal(st[i, 3:], stack[i, 3:]):
            bad.append(f"layer{i}.W_roles_modified")
        got_state = ste[i].reshape(gw.HEADS, rows, gw.ITEM_BYTES)
        if not np.array_equal(got_state, want[i]["state"].numpy()):
            bad.append(f"layer{i}.state")
    return bad


def _patterns(rows, W, rng):
    pats = {f"all_{n}": [n] * rows for n in range(W + 1)}
    pats["random"] = rng.integers(0, W + 1, size=rows).tolist()
    pats["garbage"] = [int(x) for x in rng.choice([0, 1, W, W + 1, 99, 2**31, 2**32 - 1], size=rows)]
    for lane in sorted(
        {0, rows // 2, min(15, rows - 1), min(16, rows - 1), rows - 1}
    ):  # one lane advancing, the others idle / 1; the face boundary 15 | 16
        for n in sorted({1, 2, W - 1, W} - {0}):
            if 1 <= n <= W:
                w = [0] * rows
                w[lane] = n
                pats[f"one_{lane}_{n}"] = w
    return pats


# ---- the kernel arithmetic == the oracle ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows,W", [(4, w) for w in range(2, 9)] + [(8, 2), (8, 4), (16, 2), (32, 2), (32, 3)])
def test_kernel_model_equals_reference_every_word(rows, W):
    rng = np.random.default_rng(rows * 10 + W)
    for name, words in _patterns(rows, W, rng).items():
        words = list(words) + [0] * (32 - rows)
        assert _check(rows, W, words, seed=zlib.crc32(name.encode()) % 1000) == [], (rows, W, name, words[:rows])


@pytest.mark.parametrize("W", [2, 5, 8])
def test_pending_mode_oracle_moves_no_state(W):
    """PENDING: the ring is exactly the snapshot-mode ring, the state is never touched (K-A's prologue replays the records)."""
    seqs, _, snaps, state = _build(4, W, W)
    adv = [1, W, max(W - 1, 1), 2]
    snap = gw.reference_advance(_views(seqs, snaps, state, 4, W), adv, W)
    pend = gw.reference_advance(_views(seqs, snaps, state, 4, W), adv, W, C.PENDING)
    for s, p, v in zip(snap, pend, _views(seqs, snaps, state, 4, W)):
        assert all(torch.equal(s[k], p[k]) for k in "abc") and torch.equal(p["state"], v["state"])
    assert any(not torch.equal(s["state"], p["state"]) for s, p in zip(snap, pend))


@pytest.mark.parametrize("chunk", [4096, 8192, 16384, 32768, 65536])
def test_chunk_sizes(chunk):
    assert _check(4, 8, [1, 8, 3, 0] + [0] * 28, chunk=chunk) == []


def test_ring_in_place_order_is_safe_for_every_n():
    """The patch order never reads an already patched page: dst ascending, every src greater than the dst and than every earlier dst."""
    for n in range(2, 9):
        order = gw.patch_order(n)
        patched = []
        for dst, src in order:
            assert src > dst and src not in patched
            patched.append(dst)
        assert [s for _, s in order] == [n, n + 1, n + 2] and max(s for _, s in order) <= 8 + 2  # P[1 .. W + 2]
    for W in range(2, 9):
        assert max(gw.ring_sources(W, W)) == W + 2 == gw.ring_set_pages(W)


@pytest.mark.parametrize("rows,W", [(4, 8), (4, 4), (8, 4)])
def test_every_mutant_is_detected(rows, W):
    """A mutant is detected when ANY of the patterns (a clamped garbage word, n == 1, n == 2, W - 1, an idle lane) shows a difference or an out-of-range access."""
    pats = [[W + 5, 1, 2, W - 1, 3, 1, W, 2][:rows], [0, 3, 2, 1, W, W - 1, 0, 5][:rows]]
    pats = [list(p) + [0] * (32 - rows) for p in pats]
    for mutant in WM.MUTANTS:
        found = False
        for words in pats:
            try:
                bad = _check(rows, W, words, mutant=mutant)
            except (IndexError, KeyError):
                bad = ["exception"]
            found |= bool(bad)
            if mutant in WM.EQUIVALENT:
                assert bad == [], mutant
        assert found == (mutant not in WM.EQUIVALENT), f"mutant {mutant} at rows {rows} W {W}: detected={found}"


# ---- arithmetic constants ------------------------------------------------------------------------------------------------------------------------
def test_python_arithmetic_constants():
    assert gw.PAGES == 64 and gw.HEADS == 8 and gw.ITEM_BYTES == 65536 and gw.ring_set_pages(8) == 10
    assert gw.l1_bytes(8) == 2 * 2048 + 2 * 10 * 2048 + 2 * 16384 == 77_824
    assert gw.l1_bytes(2) < gw.l1_bytes(8) < 770 * 1024
    assert gw.max_state_units(30, 4, 110) == -(-30 * 4 * 8 // 110)
    assert [gw.row_offset(lane, h) for lane, h in ((0, 0), (0, 1), (15, 0), (16, 0), (31, 1))] == [
        0,
        512,
        480,
        1024,
        1536 + 480,
    ]
    assert gw.ring_page(0, 5) == 5 and gw.ring_page(10, 63) == 703
    assert gw.snap_page(8, 3, 7, 7) == ((3 * 7 + 6) * 8 + 7) * 16 == I.snapshot_index(8, 4, 3, 7, 7) * 16
    assert gw.state_page(7, 3, 4) == (7 * 4 + 3) * 16


def test_state_units_cover_exactly_the_copying_lanes():
    words = [1, 8, 0, 5] + [0] * 28
    seen = sorted(u for core in range(11) for u in gw.state_units(words, 4, 8, 3, 11, core))
    assert seen == sorted((layer, lane, head) for layer in range(3) for lane in (0, 3) for head in range(8))
    assert gw.state_units([8] * 32, 4, 8, 30, 110, 0) == []  # adv == W: no state unit at all
    assert gw.state_units([0] * 32, 4, 8, 30, 110, 0) == []  # idle: none


# ---- kernel source <-> python constants ----------------------------------------------------------------------------------------------------------
def test_kernel_source_matches_the_python_transcription():
    src = KERNEL.read_text()
    assert f"layer_words = {C.LAYER_WORDS}" in src and "lane_words = 32" in src
    assert re.search(r"enum : uint32_t \{ w_ring = 0, w_snap = 1, w_state = 2 \}", src)
    assert (C.W_RING, C.W_SNAP, C.W_STATE) == (0, 1, 2)
    assert "constexpr uint32_t set_pages = W + 2;" in src
    assert "return word < W ? word : W;" in src  # the clamp
    i = [
        src.index(s)
        for s in (
            "page_l1(set, 1), page_l1(set, n), lane",
            "page_l1(set, 2), page_l1(set, n + 1), lane",
            "page_l1(set, 3), page_l1(set, n + 2), lane",
        )
    ]
    assert i == sorted(i)  # the patches in ascending destination order
    assert "if (n >= 2)" in src and "n >= 1 && n < W" in src  # n == 1: plain shift; copy only 1 <= n < W
    assert "(lane_of(j) * (W - 1) + n - 1) * heads + head_of(j)" in src  # the I5 snapshot unit index
    assert "{.page_id = d * pages + page}" in src and "{.page_id = s * pages + page}" in src  # role stride = pages
    ctas = re.findall(r"get_compile_time_arg_val\((\d+)\)", src)
    assert ctas == [str(i) for i in range(9)] and "TensorAccessorArgs<9>()" in src
    assert re.findall(r"get_arg_val<uint32_t>\((\d+)\)", src) == ["0", "1"]


def test_kernel_has_no_synchronisation_primitives():
    src = "\n".join(
        re.sub(r"//.*", "", ln) for ln in KERNEL.read_text().splitlines()
    )  # code only, not the comments that say "no semaphores"
    for banned in (
        "semaphore",
        "noc_async_write_multicast",
        "mailbox",
        "cb_wait_front",
        "cb_push_back",
        "push_back(",
        "wait_front(",
    ):
        assert banned not in src, banned


def test_shipped_path_untouched():
    """K-B1 adds files only: the shipped gdn_commit program and its python (k = 1 path) are byte-identical to the K-0 base."""
    root = Path(gw.__file__).parent
    base = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            "39004024a41",
            "--",
            str(root / "__init__.py"),
            str(root / "kernels" / "commit.cpp"),
        ],
        capture_output=True,
        text=True,
    )
    assert base.returncode == 0 and base.stdout.strip() == "", base.stdout + base.stderr


# ---- JIT compile + plan checks on the mock device (own process, no hardware) --------------------------------------------------------------------------
MOCK_SCRIPT = Path(__file__).resolve().parent / "perf" / "commit" / "wide_mock_compile.py"
MOCK_DESC = Path(
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
)


@pytest.mark.skipif(not MOCK_DESC.is_file(), reason="mock cluster descriptor not available")
@pytest.mark.parametrize("rows,layers,W,mode", [(4, 2, 8, "snapshot"), (4, 2, 8, "pending"), (8, 30, 4, "snapshot")])
def test_both_kernels_compile_and_the_plan_is_consistent_on_the_mock_device(rows, layers, W, mode):
    env = {k: v for k, v in os.environ.items() if k != "TT_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[5]) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, str(MOCK_SCRIPT), str(rows), str(layers), str(W), mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        cwd=str(Path(__file__).resolve().parents[5]),
    )
    out = r.stdout + r.stderr
    assert "PLAN PROBLEM" not in out, [ln for ln in out.splitlines() if "PLAN PROBLEM" in ln]
    assert "PLAN OK" in out and "COMPILED" in out, out[-3000:]
