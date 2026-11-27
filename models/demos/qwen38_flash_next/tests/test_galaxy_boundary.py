# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The decode block boundary (Task 113, tt/fused/boundary.py DecodeBoundary) on Galaxy (8, 4) against the layer's
separate ops, at decode shapes: one user per chip, a mesh row's 4 users in one tile row, real Flash-Next dims (random
weights).

Per boundary kind, the block output arrives as each chip's partial:
- reduce, bf16 (MoE: the TP partial sum of the routed + shared experts),
- reduce, fp32 (GDN: the out projection's partial, fp32),
- gather, bf16 (attention: the chip's own user's full output, [1, 1, 1, H]).
The chain is the layer without the boundary: ttnn.all_reduce / all_gather, the fused hyper-connection write
(forward_post) and read (forward_pre, or the final mixer's mix).

Modes: staged (the separate programs) and fused_write (stage 1: the write inside the read's program A). Both take the
TP reduce from the same ttnn op, so staged must be the chain bit for bit and fused_write within 1 bf16 ulp (ONE_ULP_MODES); a later mode that sums the partials itself (fp32,
accepted for the MoE partials) is compared by PCC (BITWISE_MODES).

Checks: every chip matches the chain, the 4 chips of a row hold the same residual bit for bit (it is replicated), and
the result matches the torch reference (tests/boundary_reference.py); then eager vs traced replay on rewritten inputs,
and the program cache. Task 80's own tests (test_galaxy_hyper_connection.py) cover the read without the write stage.
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import boundary_reference as bref
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tt.fused import boundary as bd
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection

TP_AXIS = 1
STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)
CHAIN_PCC = 0.9999  # fused vs chain: the same rounding points, another summation order
REFERENCE_PCC = 0.999
TRACE_REGION_BYTES = 32 << 20
KINDS = [(bd.REDUCE, ttnn.bfloat16), (bd.REDUCE, ttnn.float32), (bd.GATHER, ttnn.bfloat16)]
KIND_IDS = ["moe_reduce_bf16", "gdn_reduce_fp32", "attention_gather"]
MODES = [bd.STAGED, bd.FUSED_WRITE]
MODE_IDS = ["staged", "fusedwrite"]
BITWISE_MODES = (bd.STAGED,)  # the separate programs: the chain bit for bit
# fused_write: the residual update h + 2gy is rounded once from the fp32 dest, the chain rounds it through its own op;
# on the Galaxy (2026-11-18) ~1.2% of the residual's elements landed on the neighbouring bf16 value (exactly 1 ulp,
# PCC >= 0.9999987), nothing further. So the residual is held to <= 1 bf16 ulp per element plus RESIDUAL_ULP_PCC, and
# the block input and gains (computed from that residual) to the chain's PCC / gain tolerances below.
ONE_ULP_MODES = (bd.FUSED_WRITE,)
RESIDUAL_ULP_PCC = 0.99999


def _hc(mesh, cfg, seed, combine=True):
    module = ref.hyper_connection(cfg, seed=seed, combine=combine)
    hc = HyperConnection(
        mesh,
        cfg.hidden_size,
        cfg.hc_count,
        cfg.hc_lowrank,
        ref.state_dict(module),
        eps=cfg.rms_norm_eps,
        combine=combine,
        fused=True,
    )
    return hc, module


def _host_inputs(mesh, cfg, kind, seed):
    """(h [rows, users, 4H], partials [rows, cols, n, H]) with users = cols (one user per chip); a gather partial is one
    row (the chip's own user)."""
    rows, cols = mesh.shape
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(cfg.hidden_size)
    h = (torch.randn(rows, cols, cfg.hc_count * cfg.hidden_size, generator=g) * scales).to(torch.bfloat16)
    n = cols if kind == bd.REDUCE else 1
    partials = torch.randn(rows, cols, n, cfg.hidden_size, generator=g)
    return h, partials


def _per_chip(mesh, partials, dtype):
    """partials [rows, cols, n, H] -> chip (r, c) holds [1, 1, n, H] = partials[r, c]."""
    return ttnn.from_torch(
        partials,
        device=mesh,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
    )


def _chain(kind, h, gains, partial, write_hc, read_hc):
    """The layer without the boundary."""
    if kind == bd.REDUCE:
        y = ttnn.all_reduce(partial, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    else:
        y = ttnn.all_gather(partial, dim=2, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    h_new = write_hc.forward_post(h, y, gains)
    ttnn.deallocate(y)
    if read_hc.combine:
        x, next_gains = read_hc.forward_pre(h_new)
    else:
        x, next_gains = read_hc.mix(h_new), None
    return h_new, x, next_gains


def _read(mesh, outputs):
    return [None if t is None else per_device(mesh, t) for t in outputs]


def _reference(kind, h, partials, gains, read_module, cfg):
    """The torch boundary per mesh row, with the device's write gains -> (h', x, g') stacked over the rows."""
    weights = bref.device_weights(read_module)
    outs = []
    for r in range(h.shape[0]):
        slots = partials[r].float() if kind == bd.REDUCE else bref.row_placed(partials[r, :, 0].float())
        outs.append(bref.boundary(slots, h[r].float(), gains[r, 0], weights, cfg.hc_count, cfg.rms_norm_eps))
    return [None if o[0] is None else torch.stack(o) for o in zip(*outs)]


def _assert_replicated(t, what):
    """Every chip of a row holds the same values, bit for bit."""
    for c in range(1, t.shape[1]):
        torch.testing.assert_close(t[:, c], t[:, 0], rtol=0, atol=0, msg=f"{what}: column {c} differs from column 0")


def _diff_line(a, b):
    """How far a is from b: mismatched elements, max abs difference, max distance in units of last place (same-sign
    bit patterns), PCC. Printed before the comparison so a failing run says whether it is rounding or a wrong value."""
    a, b = a.detach().cpu(), b.detach().cpu()
    bits = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}.get(a.dtype)
    ulp = "n/a"
    if bits is not None and a.dtype == b.dtype:
        ulp = int((a.contiguous().view(bits).long() - b.contiguous().view(bits).long()).abs().max())
    af, bf = a.float().flatten(), b.float().flatten()
    pcc = float(torch.corrcoef(torch.stack([af, bf]))[0, 1]) if af.numel() > 1 else float("nan")
    return (
        f"mismatched {int((af != bf).sum())}/{af.numel()}, max abs {float((af - bf).abs().max()):.3e}, "
        f"max ulp {ulp}, pcc {pcc:.7f}"
    )


def _assert_within_one_bf16_ulp(a, b, what):
    """a and b hold bf16 values (bf16 tensors, or fp32 containers of bf16 values): every element is equal or the
    neighbouring bf16 value (adjacent bit patterns of the same sign), and the PCC is at least RESIDUAL_ULP_PCC."""
    a16, b16 = a.detach().cpu().to(torch.bfloat16), b.detach().cpu().to(torch.bfloat16)
    assert torch.equal(a16.float(), a.detach().cpu().float()) and torch.equal(
        b16.float(), b.detach().cpu().float()
    ), f"{what}: values are not bf16-representable, the 1-ulp bound does not apply"
    differ = a16 != b16  # +0 / -0 compare equal
    sign_flip = differ & (torch.signbit(a16) != torch.signbit(b16))
    assert not sign_flip.any(), f"{what}: {int(sign_flip.sum())} elements differ in sign from the chain"
    ulp = (a16.view(torch.int16).int() - b16.view(torch.int16).int()).abs()
    worst = int(ulp[differ].max()) if differ.any() else 0
    assert worst <= 1, f"{what}: up to {worst} bf16 ulp from the chain"
    af, bf = a16.float().flatten(), b16.float().flatten()
    pcc = float(torch.corrcoef(torch.stack([af, bf]))[0, 1])
    assert pcc >= RESIDUAL_ULP_PCC, f"{what}: PCC {pcc:.7f} < {RESIDUAL_ULP_PCC}"


def _assert_matches_chain(boundary, actual, chain, what):
    for name, a, b in zip(("residual", "block input", "gains"), actual, chain):
        if a is None or b is None:
            assert a is None and b is None, f"{what} {name}: one side has no gains"
            continue
        print(f"BOUNDARY_DIFF {what} {name} [{boundary.mode}]: {_diff_line(a, b)}", flush=True)
        if boundary.mode in BITWISE_MODES:
            torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"{what} {name}: {boundary.mode} must be the chain")
        elif boundary.mode in ONE_ULP_MODES and name == "residual":
            _assert_within_one_bf16_ulp(a, b, f"{what} {name} [{boundary.mode}]")
        elif name == "gains":
            torch.testing.assert_close(a[..., :4], b[..., :4], atol=2**-7, rtol=0, msg=f"{what} gains")
        else:
            for c in range(a.shape[1]):
                assert_rows_match(a[:, c : c + 1], b[:, c], CHAIN_PCC, f"{what} {name} (col {c})")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("read_combine", [True, False], ids=["next_block", "final_mixer"])
@pytest.mark.parametrize("kind, partial_dtype", KINDS, ids=KIND_IDS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_boundary_matches_the_chain(mesh_device, mode, kind, partial_dtype, read_combine):
    cfg = ref.text_config()
    write_hc, _ = _hc(mesh_device, cfg, seed=1)
    read_hc, read_module = _hc(mesh_device, cfg, seed=2, combine=read_combine)
    h, partials = _host_inputs(mesh_device, cfg, kind, seed=3)
    h_tt = to_rows(mesh_device, h[:, None])
    partial_tt = _per_chip(mesh_device, partials, partial_dtype)
    _, gains_tt = write_hc.forward_pre(h_tt)

    chain = _read(mesh_device, _chain(kind, h_tt, gains_tt, partial_tt, write_hc, read_hc))
    boundary = bd.DecodeBoundary(mesh_device, kind, tp_axis=TP_AXIS, mode=mode)
    # The fused stage must run here, not fall back to the staged path.
    assert bd.fused_supports(h_tt, gains_tt, write_hc, read_hc)
    actual = _read(mesh_device, boundary(h_tt, gains_tt, write_hc, read_hc, partial=partial_tt))

    what = f"{mode} {kind} {partial_dtype} {'next block' if read_combine else 'final mixer'}"
    _assert_matches_chain(boundary, actual, chain, what)
    _assert_replicated(actual[0], f"{what} residual")
    _assert_replicated(actual[1], f"{what} block input")

    gains = per_device(mesh_device, gains_tt)
    partial_values = partials if partial_dtype == ttnn.float32 else partials.to(torch.bfloat16).float()
    expected = _reference(kind, h, partial_values, gains, read_module, cfg)
    assert_rows_match(actual[0], expected[0], 0.99999, f"{what} residual vs reference")
    assert_rows_match(actual[1], expected[1], REFERENCE_PCC, f"{what} block input vs reference")
    if read_combine:
        for c in range(mesh_device.shape[1]):
            torch.testing.assert_close(actual[2][:, c, :, :4], expected[2], atol=2**-6, rtol=0)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("read_combine", [True, False], ids=["next_block", "final_mixer"])
def test_fp32_block_output_is_the_typecast_bitwise(mesh_device, read_combine):
    """The fused_write mode rounds the GDN's fp32 y to bf16 inside program A (kernels/hc_read/norm_compute.cpp
    block_fp32: ttnn.typecast's SFPU conversion, before the multiply). It must give what the same program gives on
    ttnn.typecast(y, bfloat16), bit for bit: the residual, the block input and the gains."""
    cfg = ref.text_config()
    write_hc, _ = _hc(mesh_device, cfg, seed=1)
    read_hc, _ = _hc(mesh_device, cfg, seed=2, combine=read_combine)
    h, partials = _host_inputs(mesh_device, cfg, bd.REDUCE, seed=3)
    h_tt = to_rows(mesh_device, h[:, None])
    partial_tt = _per_chip(mesh_device, partials, ttnn.float32)
    _, gains_tt = write_hc.forward_pre(h_tt)
    boundary = bd.DecodeBoundary(mesh_device, bd.REDUCE, tp_axis=TP_AXIS, mode=bd.FUSED_WRITE)
    y = boundary.block_output(partial_tt)
    assert y.dtype == ttnn.float32
    y_host = per_device(mesh_device, y)
    assert not torch.equal(y_host.to(torch.bfloat16).float(), y_host), "y holds bf16 values only: nothing to round"
    y_bf16 = ttnn.typecast(y, ttnn.bfloat16)
    assert bd.fused_supports(h_tt, gains_tt, write_hc, read_hc)

    folded = _read(mesh_device, boundary(h_tt, gains_tt, write_hc, read_hc, y=y))
    typecast = _read(mesh_device, boundary(h_tt, gains_tt, write_hc, read_hc, y=y_bf16))
    for name, a, b in zip(("residual", "block input", "gains"), folded, typecast):
        if a is None or b is None:
            assert a is None and b is None and not read_combine, f"{name}: one side has no gains"
            continue
        print(f"BOUNDARY_DIFF fp32 y folded vs typecast {name}: {_diff_line(a, b)}", flush=True)
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=f"{name}: fp32 y rounded in the program differs")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("kind, partial_dtype", KINDS, ids=KIND_IDS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_boundary_caches_and_traces(mesh_device, mode, kind, partial_dtype):
    """The boundary compiles once (new tensors are program-cache hits) and replays from a trace on inputs rewritten in
    place (the residual, the write's gains and the partial at their captured addresses), equal to the eager chain."""
    cfg = ref.text_config()
    write_hc, _ = _hc(mesh_device, cfg, seed=4)
    read_hc, _ = _hc(mesh_device, cfg, seed=5)
    boundary = bd.DecodeBoundary(mesh_device, kind, tp_axis=TP_AXIS, mode=mode)
    rows_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None))
    chip_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1))

    def device_inputs(seed):
        h, partials = _host_inputs(mesh_device, cfg, kind, seed)
        h_tt = to_rows(mesh_device, h[:, None])
        return h, partials, h_tt, _per_chip(mesh_device, partials, partial_dtype)

    def expected(h_tt, partial_tt):
        _, gains = write_hc.forward_pre(h_tt)
        return gains, _read(mesh_device, _chain(kind, h_tt, gains, partial_tt, write_hc, read_hc))

    _, _, h_tt, partial_tt = device_inputs(seed=6)
    gains_tt, _ = expected(h_tt, partial_tt)
    for t in boundary(h_tt, gains_tt, write_hc, read_hc, partial=partial_tt):
        ttnn.deallocate(t)  # compiles
    programs = mesh_device.num_program_cache_entries()
    _, _, h2, p2 = device_inputs(seed=7)
    gains2, chain2 = expected(h2, p2)
    other = _read(mesh_device, boundary(h2, gains2, write_hc, read_hc, partial=p2))
    assert mesh_device.num_program_cache_entries() == programs, "new tensors compiled the boundary again"
    _assert_matches_chain(boundary, other, chain2, "new tensors")

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = boundary(h_tt, gains_tt, write_hc, read_hc, partial=partial_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (8, 9):
            h3, partials3 = _host_inputs(mesh_device, cfg, kind, seed)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(h3[:, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rows_mapper),
                h_tt,
            )
            host_partial = ttnn.from_torch(
                partials3, dtype=partial_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=chip_mapper
            )
            ttnn.copy_host_to_device_tensor(host_partial, partial_tt)
            # The write's gains come from the previous read: recompute them for the new residual, into the captured
            # gains buffer.
            _, fresh_gains = write_hc.forward_pre(h_tt)
            ttnn.copy(fresh_gains, gains_tt)
            ttnn.deallocate(fresh_gains)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            _, chain3 = expected(h_tt, partial_tt)
            _assert_matches_chain(boundary, _read(mesh_device, traced), chain3, f"trace replay seed {seed}")
    finally:
        ttnn.release_trace(mesh_device, trace_id)
