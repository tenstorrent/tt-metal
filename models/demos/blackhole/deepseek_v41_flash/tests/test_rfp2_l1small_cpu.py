# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_RFP2_FINAL_SIZES on rel11n, L1_SMALL (CPU only). szi_b8 [M] died with an L1_SMALL OOM in the 3072 size's own SnapshotSendML
(4 x 16 B global semaphores), after its 1600 B words slab.

* one SnapshotSend a mesh (the window tables') and one SnapshotSendML a (mesh, layer count) for every P size under the flag; a new one
  per size without it (as before);
* the exactness argument's precondition, checked in the kernel sources: each send's home kernel takes its arrivals back at the end
  (-1 a block; -seen[b] in the multi-layer one), so the counters are 0 between calls, whichever size made the call;
* p7_inproc checks the added size's L1_SMALL need before its first allocation and fails with the numbers.
"""

import sys
import types

import pytest

from models.demos.blackhole.deepseek_v41_flash.tests.test_pone_wire_cpu import (  # noqa: F401 (fixtures)
    env,
    expect_error,
)


@pytest.fixture
def mods(monkeypatch):
    import ttnn

    try:
        import ttnn.bringup.grouped_matmul_ttnn  # noqa: F401
    except ImportError:
        b, g = types.ModuleType("ttnn.bringup"), types.ModuleType("ttnn.bringup.grouped_matmul_ttnn")
        g.supported = lambda *a, **k: False
        g.__getattr__ = lambda name: (lambda *a, **k: 1)
        b.grouped_matmul_ttnn = g
        monkeypatch.setitem(sys.modules, "ttnn.bringup", b)
        monkeypatch.setitem(sys.modules, "ttnn.bringup.grouped_matmul_ttnn", g)
        monkeypatch.setattr(ttnn, "bringup", b, raising=False)
    from models.demos.deepseek_v41_flash_d_p.tt import attention as A
    from models.demos.deepseek_v41_flash_d_p.tt import snapshot_send as SS
    from models.demos.deepseek_v41_flash_d_p.tt import snapshot_send_ml as SML

    monkeypatch.setattr(SS, "_SHARED", {})
    return A, SS, SML


class _Made:
    n = 0

    def __init__(self, *a):
        _Made.n += 1
        self.args = a


def test_ml_send_shared_only_under_the_flag(env, mods):
    A, SS, SML = mods
    m1, m2 = object(), object()
    a, b = SML.ml_for(m1, 40, cls=_Made), SML.ml_for(m1, 40, cls=_Made)
    assert a is not b  # (off: one per model, as before)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    c, d = SML.ml_for(m1, 40, cls=_Made), SML.ml_for(m1, 40, cls=_Made)
    assert c is d and c.args == (m1, 40)
    assert SML.ml_for(m2, 40, cls=_Made) is not c and SML.ml_for(m1, 21, cls=_Made) is not c


def test_window_tables_share_the_snapshot_send(env, mods, monkeypatch):
    A, SS, SML = mods
    monkeypatch.setattr(A, "cheap_snapshot", lambda: True)
    monkeypatch.setattr(SS, "SnapshotSend", _Made)
    mesh = object()

    def tables():
        t = object.__new__(A.WindowTables)
        t.geo, t.mesh, t._snap_send = types.SimpleNamespace(n=32), mesh, None
        return t

    t5120, t3072 = tables(), tables()
    assert t5120.snapshot_send() is not t3072.snapshot_send()  # (off: each size's tables its own)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    t5120, t1024, t3072 = tables(), tables(), tables()
    assert t5120.snapshot_send() is t1024.snapshot_send() is t3072.snapshot_send()


def test_kernels_take_their_arrivals_back(mods):
    """the counters every size's calls share return to 0 at each call's end: SnapshotSend's home kernel adds -1 a received block,
    SnapshotSendML's adds -seen[b] (the call's arrivals of block b); the port cores' semaphores are program-local (reset to 0 at their
    end). With one P chunk at a time on CQ0, a call of one size starts after the previous call of any size has ended."""
    A, SS, SML = mods
    assert "noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(15 + b)), 0u - 1u);" in SS._HOME_KERNEL
    assert "0u - seen[b]" in str(SML._HOME_ML)


def test_p7_checks_l1_small_before_the_added_size(env, monkeypatch, expect_error):
    from pf_two_node import p7_inproc
    from pf_two_node import p7_memprobe as MP

    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    p = object.__new__(p7_inproc.PInProc)
    p.md, logs = object(), []
    p.log = logs.append
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

    monkeypatch.setattr(MBA, "words_slabs", lambda mesh=None: {5120: (1600, 2304), 1024: (1520, 2304)})
    monkeypatch.setattr(MBA, "added_size_words_slab", lambda c, mesh=None: 1600)
    l1 = {
        "before_sizes": {"alloc": 18000, "free": 6576},
        1024: {"after": {"alloc": 21300, "free": 3276}, "delta": 3300},
    }
    monkeypatch.setattr(MP, "l1_small", lambda md: {"alloc": 21300, "free": 3276})
    p._check_l1_small(3072, l1)  # (3300 - 2304 + 1600 + 512 = 3108 <= 3276: builds)
    assert "needs ~2596 B" in logs[-1] and "= 3108 B" in logs[-1]
    monkeypatch.setattr(MP, "l1_small", lambda md: {"alloc": 23616, "free": 960})
    with expect_error(RuntimeError, r"free 960 B .*= 3108 B.*short by 2148 B"):
        p._check_l1_small(3072, l1)
    monkeypatch.setattr(MP, "l1_small", lambda md: None)
    p._check_l1_small(3072, l1)  # (no view: logged, not checked)
    assert "not checked" in logs[-1]


def test_lane_words_slab(env, monkeypatch, expect_error):
    """DSV41_RFP2_LANE_WORDS_SLAB (with the flag): the lane's MoE words slab trimmed too ("auto": the main block's use, 1600 at B=8)"""
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

    monkeypatch.setattr(MBA, "words_slabs", lambda mesh=None: {5120: (1600, 2304)})
    env.setenv("PONE_P_SIZES", "5120,1024,3072")
    env.setenv("DSV41_RFP2_LANE_WORDS_SLAB", "auto")
    assert MBA.added_size_words_slab(1024) is None  # (only with DSV41_RFP2_FINAL_SIZES)
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    assert MBA.added_size_words_slab(1024) == 1600 and MBA.added_size_words_slab(5120) is None
    assert MBA.added_size_words_slab(3072) is None  # (the added size has its own switch, unset here)
    env.setenv("DSV41_RFP2_SIZE_WORDS_SLAB", "auto")
    assert MBA.added_size_words_slab(3072) == 1600
    env.setenv("DSV41_RFP2_LANE_WORDS_SLAB", "1500")
    with expect_error(ValueError, "DSV41_RFP2_LANE_WORDS_SLAB"):
        MBA.added_size_words_slab(1024)


def test_size_dram_alias(env):
    """DSV41_RFP2_SIZE_ALIAS / LANE_ALIAS: the main block and the aliased sizes' blocks get the same DRAM share group (the main chunk)
    and the same routed-rows floor (the main chunk's worst case), so the C++ pool's y / xbuf specs match and one copy serves them
    """
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA

    shape, epc, rc, k = (4, 8), 8, 2, 6
    env.setenv("PONE_P_SIZES", "5120,1024,3072")
    env.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    assert all(MBA.size_dram_alias(c, shape, epc, rc, k) is None for c in (5120, 3072, 1024))  # (off)
    env.setenv("DSV41_RFP2_SIZE_ALIAS", "1")
    main = MBA.size_dram_alias(5120, shape, epc, rc, k)
    # (32 chips, 160 tokens a chip at 5120, top-6 of 10 slots: ceil32(32 x 160 x 6) + 32 x 10)
    assert main == (-(-32 * 160 * 6 // 32) * 32 + 320, 5120)
    assert MBA.size_dram_alias(3072, shape, epc, rc, k) == main  # (the 3072 block: the main block's spec)
    assert MBA.size_dram_alias(1024, shape, epc, rc, k) is None  # (the lane: its own switch)
    env.setenv("DSV41_RFP2_LANE_ALIAS", "1")
    assert MBA.size_dram_alias(1024, shape, epc, rc, k) == main
    env.setenv("DSV41_RFP2_SIZE_ALIAS", "0")
    assert MBA.size_dram_alias(3072, shape, epc, rc, k) is None and MBA.size_dram_alias(5120, shape, epc, rc, k) == main
    env.delenv("DSV41_RFP2_FINAL_SIZES")
    assert MBA.size_dram_alias(1024, shape, epc, rc, k) is None  # (only with the third size)
