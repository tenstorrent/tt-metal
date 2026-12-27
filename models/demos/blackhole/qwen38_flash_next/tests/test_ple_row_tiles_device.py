# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The PLE host row's tilize on one core (fused ``ple.row_tiles``) against ``ttnn.to_layout(TILE)``: every device's
padded tiles bit for bit, padding rows included, eager over a dirtied output address and traced."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, replay_trace, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

HIDDEN = 2560


def _padded_shards(tensor) -> list[torch.Tensor]:
    return [shard.cpu().to_torch_with_padded_shape() for shard in ttnn.get_device_tensors(tensor)]


def _assert_bitwise(actual, expected, label: str) -> None:
    for device, (got, want) in enumerate(zip(_padded_shards(actual), _padded_shards(expected), strict=True)):
        assert got.shape == want.shape == (1, 1, 32, HIDDEN // 4), f"{label}, device {device}: {tuple(got.shape)}"
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"{label}, device {device}: tiles differ"


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 1_000_000}], indirect=True)
def test_ple_row_tiles(mesh_device):
    owned = []
    try:
        for seed in (801, 802, 803):
            rng = torch.Generator().manual_seed(seed)
            host = torch.randn(1, 1, 1, HIDDEN, generator=rng).to(torch.bfloat16)
            row = upload(mesh_device, host, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, shard_dim=3)
            owned.append(row)
            expected = ttnn.to_layout(row, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            owned.append(expected)
            dirt = upload(mesh_device, torch.randn(1, 1, 32, HIDDEN, generator=rng), ttnn.bfloat16, shard_dim=3)
            ttnn.deallocate(dirt)
            actual = fused_ple.row_tiles(row)
            owned.append(actual)
            _assert_bitwise(actual, expected, f"seed {seed} eager")
            replay_trace(
                mesh_device,
                lambda: [fused_ple.row_tiles(row)],
                lambda outputs: _assert_bitwise(outputs[0], expected, f"seed {seed} traced"),
                owned,
            )
            print(f"RESULT ple row_tiles seed {seed}: tiles bitwise equal to to_layout on 4 devices, eager + traced")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


def _per_call_us(mesh, op, short=10, long=40, reps=5) -> float:
    def replay_ms(n):
        op()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(n):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(reps):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e3)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times)

    return (replay_ms(long) - replay_ms(short)) / (long - short) * 1e3


def _gather(tensor, like):
    tensor.update_tensor_topology(like.tensor_topology())
    return ttnn.all_gather(tensor, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_ple_pair_norms(mesh_device):
    """The key/query pair (one stats program, one stats gather, one normalize program, one norm gather, the gate on the
    pair) against the chain of separate norms and gathers and the gate: the gated output bit for bit."""

    compute = ttnn.init_device_compute_kernel_config(  # Qwen38TTNNPLE.compute_config
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    owned = []
    try:
        for seed in (811, 812, 813):
            rng = torch.Generator().manual_seed(seed)
            key, query = (
                upload(mesh_device, torch.randn(1, 1, 4, HIDDEN, generator=rng), ttnn.bfloat16, shard_dim=3)
                for _ in range(2)
            )
            weights = [
                upload(mesh_device, 1 + 0.1 * torch.randn(1, 1, 4, HIDDEN, generator=rng), ttnn.float32, shard_dim=3)
                for _ in range(2)
            ]
            value = upload(mesh_device, torch.randn(1, 1, 1, HIDDEN, generator=rng), ttnn.bfloat16, shard_dim=3)
            owned += [key, query, value, *weights]

            def separate(with_chain=True):
                globals_ = []
                for x, w in ((key, weights[0]), (query, weights[1])):
                    gathered = _gather(fused_ple.stats(x), x)
                    norm = fused_ple.normalize(x, gathered, w)
                    ttnn.deallocate(gathered)
                    globals_.append(_gather(norm, x))
                    ttnn.deallocate(norm)
                out = fused_ple.gate(globals_[0], globals_[1], value)
                chain, rest = None, []
                if with_chain:
                    chain, *rest = fused_ple.gate_composed(globals_[0], globals_[1], value, compute)
                for t in [*globals_, *rest]:
                    ttnn.deallocate(t)
                return out, chain

            def pair():
                gathered = _gather(fused_ple.stats_pair(key, query), key)
                norms = fused_ple.normalize_pair(key, query, gathered, weights[0], weights[1])
                ttnn.deallocate(gathered)
                pair_global = _gather(norms, key)
                ttnn.deallocate(norms)
                out = fused_ple.gate_pair(pair_global, value)
                ttnn.deallocate(pair_global)
                return out

            expected, chain = separate()
            owned += [expected, chain]
            want = [shard.cpu().to_torch_with_padded_shape() for shard in ttnn.get_device_tensors(expected)]
            for device, (g, w) in enumerate(zip(_padded_shards(chain), want, strict=True)):
                assert torch.equal(
                    g[:, :, :4].view(torch.int16), w[:, :, :4].view(torch.int16)
                ), f"seed {seed}, device {device}: fused gate differs from the ttnn chain (gate_composed)"

            def check(outputs, label):
                got = [shard.cpu().to_torch_with_padded_shape() for shard in ttnn.get_device_tensors(outputs[0])]
                for device, (g, w) in enumerate(zip(got, want, strict=True)):
                    assert torch.equal(
                        g[:, :, :4].view(torch.int16), w[:, :, :4].view(torch.int16)
                    ), f"seed {seed} {label}, device {device}: gated rows differ"

            def pair_products():
                gathered = _gather(fused_ple.stats_pair(key, query), key)
                norms = fused_ple.normalize_pair(key, query, gathered, weights[0], weights[1])
                ttnn.deallocate(gathered)
                norms.update_tensor_topology(key.tensor_topology())
                prods = fused_ple.products(norms)
                ttnn.deallocate(norms)
                products_global = _gather(prods, key)
                ttnn.deallocate(prods)
                out = fused_ple.gate(products_global, products_global, value, products_in=True)
                ttnn.deallocate(products_global)
                return out

            for label, form in (("pair", pair), ("pair+products", pair_products)):
                actual = form()
                owned.append(actual)
                check([actual], f"{label} eager")
                replay_trace(mesh_device, lambda: [form()], lambda outputs: check(outputs, f"{label} traced"), owned)
                print(f"RESULT ple {label} seed {seed}: gated bitwise equal to the separate chain and the ttnn chain")
            if seed == 811:
                forms = (("separate", lambda: separate(False)[0]), ("pair", pair), ("pair+products", pair_products))
                for label, form in forms:
                    us = _per_call_us(mesh_device, lambda: ttnn.deallocate(form()))
                    print(f"RESULT ple norms+gate form {label}: {us:.2f} us per call")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_ple_norms_against_float(mesh_device):
    """Every form of the group norm against its definition in float64, with a different weight row for each residual
    branch: ``x / sqrt(mean(x^2) + eps) * weight[branch]``. Comparing the forms with each other does not
    show a shared error."""

    compute = ttnn.init_device_compute_kernel_config(  # Qwen38TTNNPLE.compute_config
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    rng = torch.Generator().manual_seed(817)
    rows = 4
    hosts = [(torch.randn(1, rows, 4, HIDDEN, generator=rng) * 3).to(torch.bfloat16) for _ in range(2)]
    scales = [1 + 0.4 * torch.randn(1, 1, 4, HIDDEN, generator=rng) for _ in range(2)]
    want = []
    for host, scale in zip(hosts, scales):
        x = host.double()
        want.append(x * torch.rsqrt((x * x).mean(-1, keepdim=True) + fused_ple.EPS) * scale.double())
    blocks = [upload(mesh_device, host, ttnn.bfloat16, shard_dim=3) for host in hosts]
    first = [upload(mesh_device, host[:, :1], ttnn.bfloat16, shard_dim=3) for host in hosts]
    weights = [upload(mesh_device, scale, ttnn.float32, shard_dim=3) for scale in scales]

    def check(label, out, expected):
        got = torch.cat([ttnn.to_torch(shard).double() for shard in ttnn.get_device_tensors(out)], dim=3)
        ttnn.deallocate(out)
        error = (got - expected).norm(dim=-1) / expected.norm(dim=-1)
        assert error.max() < 0.01, f"{label}: relative error by row and branch {error.tolist()}"

    for x, w, expected in zip(first, weights, want):
        gathered = _gather(fused_ple.stats(x), x)
        check("normalize", fused_ple.normalize(x, gathered, w), expected[:, :1])
        check("group_norm_composed", fused_ple.group_norm_composed(x, gathered, w, compute), expected[:, :1])
    gathered = _gather(fused_ple.stats_pair(*first), first[0])
    check(
        "normalize_pair", fused_ple.normalize_pair(*first, gathered, *weights), torch.cat([e[:, :1] for e in want], 1)
    )
    gathered = _gather(fused_ple.stats_lanes(blocks[0], rows, second=blocks[1]), blocks[0])
    out = fused_ple.normalize_lanes(blocks[0], gathered, weights[0], rows, second=blocks[1], second_weight=weights[1])
    check("normalize_lanes", out, torch.cat(want, 1))
