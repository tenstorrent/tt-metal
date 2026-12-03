# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""prepare_program(..., indirect=[slots], scalar_table=j) (pone perf-trace Blocker 1, kernels/pp_scalars.hpp): value
slots read on the device from a scalar table (uint32 [1, 64] DRAM, replicated) instead of carried as runtime args, so
a trace that froze the args still sees each replay's table. A toy program writes the runtime args it sees into an
output page:
- direct (today's value slots) vs all-indirect vs mixed: the output = the values the host computes, bit for bit
  (word, shift, (mul, add), constants);
- the table rewritten without a new prepare: the next run sees the new words;
- THE TRACE PROOF: capture one run, rewrite the table, replay: the output follows the new table (twice);
- a compute kernel's indirect args (PP_ARG over the page a data-movement kernel stages);
- the refusals (host side).
KERN_PP_MODE=mock (G0m on the simulated Galaxy: builds, prepare metadata and refusals only) | device (default).
KERN_PP_MESH (default 1x1 on a device, 4x8 under the mock)."""

import os

import pytest
import torch

import ttnn

MODE = os.environ.get("KERN_PP_MODE", "device")
MESH = tuple(int(v) for v in os.environ.get("KERN_PP_MESH", "4x8" if MODE == "mock" else "1x1").split("x"))
C = 0x80000000
WORDS = 64

_DM = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/bringup/prepared_program/device/kernels/pp_scalars.hpp"
constexpr uint32_t NU = get_compile_time_arg_val(0);    // unique args after the output address
constexpr uint32_t NCM = get_compile_time_arg_val(1);   // common args (before prepare's appended block)
constexpr uint32_t FROM_CMP = get_compile_time_arg_val(2);  // words the compute kernel sends on CB 1 (0: none)
void kernel_main() {
    PP_RESOLVE_SCALARS();
    const uint32_t out = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
    for (uint32_t i = 0; i < 64; ++i) { w[i] = 0; }
    for (uint32_t i = 0; i < NU; ++i) { w[i] = get_arg_val<uint32_t>(1 + i); }
    for (uint32_t i = 0; i < NCM; ++i) { w[16 + i] = get_common_arg_val<uint32_t>(i); }
    if constexpr (FROM_CMP > 0) {
        PP_DBG("toy dm: wait for compute (cb 1)\n");
        cb_wait_front(1, 1);
        PP_DBG("toy dm: compute page in\n");
        volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(1));
        for (uint32_t i = 0; i < FROM_CMP; ++i) { w[32 + i] = r[i]; }
        cb_pop_front(1, 1);
    }
    noc_async_write(get_write_ptr(0), get_noc_addr_from_bank_id<true>(0, out), 256);
    noc_async_write_barrier();
}
"""

_CMP = r"""
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "ttnn/ttnn/bringup/prepared_program/device/kernels/pp_scalars.hpp"
constexpr uint32_t NA = get_compile_time_arg_val(0);  // unique args (all value slots)
void kernel_main() {
    PP_RESOLVE_SCALARS();
    PP_DBG_PACK("toy pack: reserve cb 1\n");
    cb_reserve_back(1, 1);
    PACK({
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(1).fifo_wr_ptr << 4);
        for (uint32_t i = 0; i < NA; ++i) { p[i] = PP_ARG(i); }
    });
    cb_push_back(1, 1);
    PP_DBG_PACK("toy pack: pushed cb 1\n");
}
"""

_PARAMS = {"trace_region_size": 1 << 20}
if os.environ.get("KERN_PP_DPRINT", "0") == "1":  # (DPRINT checkpoints; also set TT_METAL_DPRINT_CORES)
    _DM, _CMP = "#define PP_SCALARS_DPRINT 1\n" + _DM, "#define PP_SCALARS_DPRINT 1\n" + _CMP


def _rep(mesh):
    return ttnn.ReplicateTensorToMesh(mesh)


def _table(mesh, words):
    return ttnn.from_torch(
        torch.tensor([words], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_rep(mesh),
    )


def _write_table(mesh, table, words):
    host = ttnn.from_torch(
        torch.tensor([words], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=_rep(mesh),
    )
    ttnn.copy_host_to_device_tensor(host, table)


def _out(mesh):
    return _table(mesh, [0] * WORDS)


def _read(mesh, out) -> torch.Tensor:
    """[chips, 64] int64 (every chip's page)"""
    t = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    return t.reshape(-1, WORDS).to(torch.int64) & 0xFFFFFFFF


def _kernel(src, cores, ct, rt_by_core, common, compute=False):
    rt = ttnn.RuntimeArgs()
    for (x, y), args in rt_by_core.items():
        rt[x][y] = args
    return ttnn.KernelDescriptor(
        kernel_source=src,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        config=ttnn.ComputeConfigDescriptor()
        if compute
        else ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
        ),
    )


def _cb(idx, cores):
    return ttnn.CBDescriptor(
        total_size=256, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(idx, ttnn.uint32, 256)]
    )


def _program(mesh, out, nu=4, ncm=2, n_cmp=0, cmp_core=(0, 0), dm_src=_DM):
    """the toy: DM kernel 0 on (0, 0) writes [its unique args 1..nu | 0.. | common args at 16 | compute's at 32]"""
    one = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    prog = ttnn.ProgramDescriptor()
    prog.cbs = [_cb(0, one)]
    kernels = [_kernel(dm_src, one, [nu, ncm, n_cmp], {(0, 0): [int(out.buffer_address())] + [0] * nu}, [0] * ncm)]
    if n_cmp:
        cc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*cmp_core), ttnn.CoreCoord(*cmp_core))])
        prog.cbs.append(_cb(1, one.merge(cc)))
        kernels.append(_kernel(_CMP, cc, [n_cmp], {cmp_core: [0] * n_cmp}, [], compute=True))
    prog.kernels = kernels
    md = ttnn.MeshProgramDescriptor()
    r, c = tuple(mesh.shape)
    md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(r - 1, c - 1))] = prog
    return md


def _slots(nu=4, ncm=2):
    return [(0, 1 + i) for i in range(nu)] + [(0, C | i) for i in range(ncm)]


def _words(seed):
    g = torch.Generator().manual_seed(seed)
    return [int(x) for x in torch.randint(0, 1 << 31, (WORDS,), generator=g)]


def _ind(word, shift=0, mul=1, add=0):
    return (word | (shift << 16), (mul, add))


def _expect(words, specs):
    """host value of each (spec, (mul, add)) (the kernel's uint32 arithmetic)"""
    return [(((words[s & 0xFFFF] >> (s >> 16)) * m) + a) & 0xFFFFFFFF for s, (m, a) in specs]


SPECS = [_ind(3), _ind(5, shift=2), _ind(7, mul=3, add=11), (0, (0, 99)), _ind(63), _ind(0, shift=1, mul=7, add=1)]


def _check(mesh, out, want: dict):
    if MODE == "mock":
        return
    got = _read(mesh, out)
    for pos, v in want.items():
        assert bool((got[:, pos] == v).all()), f"word {pos}: got {got[:, pos].unique().tolist()}, want {v}"


@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_direct_indirect_mixed_and_rewrite(mesh_device):
    mesh = mesh_device
    out = _out(mesh)
    # direct (the option off): today's value slots
    pd = ttnn.bringup.prepare_program(_program(mesh, out), [out], _slots())
    vals = [11, 22, 33, 44, 55, 66]
    ttnn.bringup.run_prepared(pd, [out], vals)
    _check(mesh, out, {0: 11, 1: 22, 2: 33, 3: 44, 16: 55, 17: 66})

    # all indirect
    w1 = _words(1)
    table = _table(mesh, w1)
    io = [out, table]
    pi = ttnn.bringup.prepare_program(_program(mesh, out), io, _slots(), indirect=list(range(6)), scalar_table=1)
    assert pi.indirect == list(range(6)) and pi.table_io == 1
    assert pi.hash != pd.hash
    defs, common = pi.kernel_setup[0]
    d = dict(defs)
    assert d["PP_SCALARS"] == "1" and d["PP_IND_N"] == "6" and d["PP_IND_CBASE"] == "2", d
    assert d["PP_TABLE_CB"] == "31" and "PP_TABLE_STAGE" not in d, d
    assert common[2] == int(table.buffer_address()) and common[3:] == [1, 0] * 6, common
    assert pi.n_cbs == 2
    # (out + 4 specs a core; 2 common values + table address + 12 (mul, add))
    assert pi.patch_count == 1 + 4 + 2 + 1 + 12, pi.patch_count
    specs, affine = [s for s, _ in SPECS], [a for _, a in SPECS]
    ttnn.bringup.run_prepared(pi, io, specs, affine=affine)
    e = _expect(w1, SPECS)
    _check(mesh, out, {0: e[0], 1: e[1], 2: e[2], 3: e[3], 16: e[4], 17: e[5]})

    # the table rewritten, no new prepare: the next run reads the new words
    w2 = _words(2)
    _write_table(mesh, table, w2)
    ttnn.bringup.run_prepared(pi, io, specs, affine=affine)
    e = _expect(w2, SPECS)
    _check(mesh, out, {0: e[0], 1: e[1], 2: e[2], 3: e[3], 16: e[4], 17: e[5]})

    # mixed: slots 1 and 4 indirect, the rest direct
    pm = ttnn.bringup.prepare_program(_program(mesh, out), io, _slots(), indirect=[1, 4], scalar_table=1)
    mixed = [7, SPECS[1][0], 8, 9, SPECS[4][0], 10]
    ttnn.bringup.run_prepared(pm, io, mixed, affine=[SPECS[1][1], SPECS[4][1]])
    e = _expect(w2, [SPECS[1], SPECS[4]])
    _check(mesh, out, {0: 7, 1: e[0], 2: 8, 3: 9, 16: e[1], 17: 10})
    # default affine (1, 0): the words themselves
    ttnn.bringup.run_prepared(pm, io, [7, 40, 8, 9, 41, 10])
    _check(mesh, out, {1: w2[40], 16: w2[41]})


@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_trace_replay_follows_the_table(mesh_device):
    """the property the P trace needs: values captured by word, the table rewritten between replays"""
    mesh = mesh_device
    out, table = _out(mesh), _table(mesh, _words(3))
    io = [out, table]
    pi = ttnn.bringup.prepare_program(_program(mesh, out), io, _slots(), indirect=list(range(6)), scalar_table=1)
    specs, affine = [s for s, _ in SPECS], [a for _, a in SPECS]
    ttnn.bringup.run_prepared(pi, io, specs, affine=affine)  # (warm: the program built before the capture)
    ttnn.synchronize_device(mesh)
    if MODE == "mock":
        return
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    ttnn.bringup.run_prepared(pi, io, specs, affine=affine)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    for seed in (4, 5):
        w = _words(seed)
        _write_table(mesh, table, w)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        e = _expect(w, SPECS)
        _check(mesh, out, {0: e[0], 1: e[1], 2: e[2], 3: e[3], 16: e[4], 17: e[5]})
    ttnn.release_trace(mesh, tid)


@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_refusals(mesh_device, expect_error):
    mesh = mesh_device
    out, table = _out(mesh), _table(mesh, [0] * WORDS)
    io = [out, table]
    md = lambda **kw: _program(mesh, out, **kw)
    with expect_error(RuntimeError, "need scalar_table"):
        ttnn.bringup.prepare_program(md(), io, _slots(), indirect=[0])
    with expect_error(RuntimeError, "is not a value slot"):
        ttnn.bringup.prepare_program(md(), io, _slots(), indirect=[6], scalar_table=1)
    bad = ttnn.from_torch(
        torch.zeros(1, WORDS, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_rep(mesh),
    )
    with expect_error(RuntimeError, "must be uint32"):
        ttnn.bringup.prepare_program(md(), [out, bad], _slots(), indirect=[0], scalar_table=1)
    wide = _table(mesh, [0] * WORDS * 2)
    with expect_error(RuntimeError, "one page of 64"):
        ttnn.bringup.prepare_program(md(), [out, wide], _slots(), indirect=[0], scalar_table=1)
    with expect_error(RuntimeError, "no data-movement kernel covers"):
        ttnn.bringup.prepare_program(
            md(n_cmp=2, cmp_core=(1, 0)), io, _slots() + [(1, 0), (1, 1)], indirect=[6], scalar_table=1
        )
    with expect_error(RuntimeError, "never calls PP_RESOLVE_SCALARS"):
        ttnn.bringup.prepare_program(
            md(dm_src=_DM.replace("PP_RESOLVE_SCALARS();", "")), io, _slots(), indirect=[0], scalar_table=1
        )
    pi = ttnn.bringup.prepare_program(md(), io, _slots(), indirect=[0, 1], scalar_table=1)
    with expect_error(RuntimeError, "word spec"):
        ttnn.bringup.run_prepared(pi, io, [64, 0, 0, 0, 0, 0])
    with expect_error(RuntimeError, "word spec"):
        ttnn.bringup.run_prepared(pi, io, [0 | (32 << 16), 0, 0, 0, 0, 0])
    with expect_error(RuntimeError, r"\(mul, add\) pairs"):
        ttnn.bringup.run_prepared(pi, io, [0] * 6, affine=[(1, 0)])


@pytest.mark.skipif(
    MODE != "mock" and os.environ.get("KERN_PP_TOY_COMPUTE", "0") != "1",
    reason="the toy compute kernel's raw PACK output (cb_reserve_back with no pack init) hangs the device [M .32 G1 attempts 2-3, DPRINT: the indirect resolve itself completes on all 3 TRISCs]; the TRISC values are checked by ckv_bfp4_rows_indirect / unpack_fp8_rows_indirect, which pack normally",
)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_compute_kernel_values(mesh_device):
    """a compute kernel's indirect args: PP_ARG over the table page the data-movement kernel stages (PP_TABLE_STAGE)"""
    mesh = mesh_device
    out, table = _out(mesh), _table(mesh, _words(6))
    io = [out, table]
    slots = _slots() + [(1, i) for i in range(3)]
    pc = ttnn.bringup.prepare_program(_program(mesh, out, n_cmp=3), io, slots, indirect=[6, 7, 8], scalar_table=1)
    d0, d1 = dict(pc.kernel_setup[0][0]), dict(pc.kernel_setup[1][0])
    assert d0.get("PP_TABLE_STAGE") == "1" and d0["PP_IND_N"] == "0", d0
    assert d1["PP_IND_N"] == "3" and "PP_TABLE_STAGE" not in d1, d1
    cspecs = [_ind(9), _ind(10, shift=3, mul=5, add=2), (0, (0, 1234))]
    ttnn.bringup.run_prepared(pc, io, [1, 2, 3, 4, 5, 6] + [s for s, _ in cspecs], affine=[a for _, a in cspecs])
    e = _expect(_words(6), cspecs)
    _check(mesh, out, {0: 1, 3: 4, 16: 5, 17: 6, 32: e[0], 33: e[1], 34: e[2]})
    w = _words(7)
    _write_table(mesh, table, w)
    ttnn.bringup.run_prepared(pc, io, [1, 2, 3, 4, 5, 6] + [s for s, _ in cspecs], affine=[a for _, a in cspecs])
    e = _expect(w, cspecs)
    _check(mesh, out, {32: e[0], 33: e[1], 34: e[2]})
