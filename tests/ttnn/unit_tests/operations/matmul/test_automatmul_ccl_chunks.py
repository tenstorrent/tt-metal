# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GCL4 (C8, DESIGN.md GCL4 section): tt-metal's output chunks (all_gather_minimal_matmul_async chunks / chunk_sizes,
amm.all_gather_matmul(chunks=)): the split path's 2D program writes each column chunk into its own tensor (the writers'
chunk writes, amm_och.h; a core's block may cross into the next chunk). The fused path, or a call without a 2D plan,
slices (recorded in last_info io). PCC per die and chunk against torch on the device-rounded inputs."""
import math

import pytest
import torch

import ttnn

from tests.ttnn.unit_tests.operations.matmul.test_automatmul_ccl_io import (
    AXES,
    C,
    FABRICS,
    MESH,
    R,
    ag_ref,
    amm,
    check,
    device_rounded,
    forced,
    group_x,
    mesh_per_die,
    ngroups,
    per_die,
    rank_of,
    ttnn_weight,
)

TIMEOUT = 600


def _io(wt, axis):
    cw, _ = amm()._ccl_weight(wt, "ag", cluster_axis=axis)
    li = amm()._op().automatmul_last_info(cw.layout) or {}
    return li.get("mode"), li.get("io") or []


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["split", "fused"])
@pytest.mark.parametrize("opt", ["plain", "bias_relu", "odt_bf8", "l1"])
@pytest.mark.parametrize("S, K, Nn, nch, w", [(512, 5120, 3840, 3, "prep"), (512, 5120, 3840, 3, "inplace"),
                                              (1024, 5120, 1024, 2, "inplace"), (256, 3072, 2048, 4, "prep")],
                         ids=["n3840c3_prep", "n3840c3_il", "n1024c2_il", "n2048c4_prep"])
def test_ag_chunks(mesh_device, device_params, axis, path, opt, S, K, Nn, nch, w):
    n = ngroups(axis)[1]
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    if w == "inplace":
        wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
        Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    else:
        wt = amm().prepare_ag_weight(mesh_device, Ws, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2", cluster_axis=axis)
        Wr = {r: Ws[r] for r in range(n)}
    x, xs = group_x(mesh_device, axis, S, K // n)
    kw, act, bias_r = {}, None, None
    if opt == "bias_relu":
        bs = [torch.randn(Nn) * 0.3 for _ in range(n)]
        b = mesh_per_die(mesh_device, [bs[rank_of(axis, d)].reshape(1, Nn) for d in range(R * C)], ttnn.bfloat16)
        kw["bias"] = b
        bias_r = {rank_of(axis, e): t.reshape(-1, Nn)[0] for e, t in enumerate(per_die(b))}
        act = "relu"
    if opt == "odt_bf8":
        kw["dtype"] = ttnn.bfloat8_b
    if opt == "l1":
        kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
    with forced(AG_PATH=path):
        ys = amm().all_gather_matmul(x, wt, cluster_axis=axis, activation=act, chunks=nch, **kw)
    mode, io = _io(wt, axis)
    print(f"GCL4 chunks {path}/{opt} S={S} N={Nn} c={nch} w={w}: mode {mode} io {io}")
    assert isinstance(ys, list) and len(ys) == nch
    Nc = Nn // nch
    # GCL4 hotfix: the native chunk writes run only under CCL_OCHUNK=1 (AMM_DEBUG); otherwise every chunked call slices
    from ttnn._experimental.automatmul import _debug

    sliced = any("ttnn.slice" in e for e in io)
    if _debug.get("CCL_OCHUNK") == "1" and path == "split" and w == "prep":
        assert not sliced, f"the split path's 2D program writes the chunks itself: {io}"
    elif _debug.get("CCL_OCHUNK") != "1" and path == "split":
        # (the fused path runs no matmul() on the weight, so its last_info carries no io record: values checked below)
        assert sliced, io
    floor = 0.995 if opt == "odt_bf8" else 0.998
    for c, y in enumerate(ys):
        assert list(y.shape) == [1, 1, S, Nc]
        if opt == "l1":
            assert y.memory_config().buffer_type == ttnn.BufferType.L1

        def ref(d, c=c):
            z = ag_ref(axis, xs, Wr, d, act=act, bias=bias_r)
            return z[:, c * Nc:(c + 1) * Nc]

        check(y, ref, floor, f"chunk {c} {path}/{opt}")


@MESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("form", ["chunks3", "sizes_equal", "sizes_unequal"])
def test_all_gather_minimal_matmul_async_chunks(mesh_device, device_params, axis, form):
    """tt-metal's signature: equal chunks (chunks or equal chunk_sizes) native, unequal chunk_sizes sliced"""
    n = ngroups(axis)[1]
    S, K, Nn = 512, 5120, 3072
    torch.manual_seed(0)
    Ws = [torch.randn(K, Nn) / math.sqrt(K) for _ in range(n)]
    wt = ttnn_weight(mesh_device, axis, Ws, "bf8")
    Wr = {rank_of(axis, e): t.reshape(K, Nn) for e, t in enumerate(device_rounded(wt))}
    x, xs = group_x(mesh_device, axis, S, K // n)
    kw = {"chunks": 3} if form == "chunks3" else {"chunk_sizes": [1024, 1024, 1024] if form == "sizes_equal"
                                                                else [1024, 1536, 512]}
    outs = amm().all_gather_minimal_matmul_async(x, wt, cluster_axis=axis, dtype=ttnn.bfloat16, **kw)
    sizes = kw.get("chunk_sizes") or [Nn // 3] * 3
    assert len(outs) == len(sizes)
    at = 0
    for c, (y, v) in enumerate(zip(outs, sizes)):
        assert y.shape[-1] == v
        check(y, lambda d, a=at, v=v: ag_ref(axis, xs, Wr, d)[:, a:a + v], 0.998, f"{form} chunk {c}")
        at += v
