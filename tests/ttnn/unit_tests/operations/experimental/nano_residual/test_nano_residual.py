# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import time

import pytest
import torch
import ttnn

from ttnn.operations.nano_residual import (
    HIDDEN,
    NanoResidualPrograms,
    mix_program,
    prepare_read_factors,
    prepare_write_factors,
    read,
    write,
)


def _pcc(expected, actual):
    expected = expected.float().flatten()
    actual = actual.float().flatten()
    expected = expected - expected.mean()
    actual = actual - actual.mean()
    return torch.nn.functional.cosine_similarity(expected, actual, dim=0).item()


def _host_reference(streams, update, norm_weight, read_logits, write_logits, retention_logits):
    read_factors = torch.sigmoid(read_logits.float())
    write_factors = 2 * torch.sigmoid(write_logits.float())
    retention = 1 - 0.1 * torch.sigmoid(-retention_logits.float())
    mixed = (read_factors[:, None] * streams.float()).sum(0)
    read_expected = mixed * torch.rsqrt(mixed.square().mean() + 1e-5) * norm_weight.float()
    write_expected = streams.float() * retention[:, None] + update.float()[None] * write_factors[:, None]
    return read_expected, write_expected


def _to_device(torch_tensor, device):
    mapper = ttnn.ReplicateTensorToMesh(device) if hasattr(device, "get_num_devices") else None
    return ttnn.from_torch(
        torch_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def _first_device_tensor(tensor):
    shards = ttnn.get_device_tensors(tensor)
    return shards[0] if shards else tensor


def _baseline_read(streams, norm_weight, read_factors):
    terms = []
    for stream, factor in enumerate(read_factors):
        selected = ttnn.slice(streams, (stream, 0), (stream + 1, HIDDEN))
        terms.append(ttnn.multiply(selected, float(factor)))
        ttnn.deallocate(selected)
    mixed = ttnn.add(terms[0], terms[1])
    mixed = ttnn.add(mixed, terms[2])
    for term in terms:
        ttnn.deallocate(term)
    output = ttnn.rms_norm(mixed, weight=norm_weight, epsilon=1e-5)
    ttnn.deallocate(mixed)
    return output


def _baseline_write(streams, update, write_factors, retention_factors):
    rows = []
    for stream, (write_factor, retention) in enumerate(zip(write_factors, retention_factors)):
        previous = ttnn.slice(streams, (stream, 0), (stream + 1, HIDDEN))
        retained = ttnn.multiply(previous, float(retention))
        increment = ttnn.multiply(update, float(write_factor))
        rows.append(ttnn.add(retained, increment))
        ttnn.deallocate(previous)
        ttnn.deallocate(retained)
        ttnn.deallocate(increment)
    output = ttnn.concat(rows, dim=0)
    for row in rows:
        ttnn.deallocate(row)
    return output


def _make_case(device, seed=20261220):
    generator = torch.Generator().manual_seed(seed)
    streams_torch = (0.25 * torch.randn(3, HIDDEN, generator=generator)).to(torch.bfloat16)
    update_torch = (0.1 * torch.randn(1, HIDDEN, generator=generator)).to(torch.bfloat16)
    norm_torch = (0.5 + torch.rand(1, HIDDEN, generator=generator)).to(torch.bfloat16)
    read_logits = torch.randn(3, generator=generator)
    write_logits = torch.randn(3, generator=generator)
    retention_logits = torch.randn(3, generator=generator)
    streams = _to_device(streams_torch, device)
    update = _to_device(update_torch, device)
    norm = _to_device(norm_torch, device)
    output = _to_device(torch.zeros_like(update_torch), device)
    read_factors = prepare_read_factors(read_logits.tolist())
    write_factors, retention = prepare_write_factors(write_logits.tolist(), retention_logits.tolist())
    return {
        "streams_torch": streams_torch,
        "update_torch": update_torch,
        "norm_torch": norm_torch,
        "read_logits": read_logits,
        "write_logits": write_logits,
        "retention_logits": retention_logits,
        "streams": streams,
        "update": update,
        "norm": norm,
        "output": output,
        "read_factors": read_factors,
        "write_factors": write_factors,
        "retention": retention,
    }


def _check_correctness(device, case):
    read_expected, write_expected = _host_reference(
        case["streams_torch"],
        case["update_torch"],
        case["norm_torch"],
        case["read_logits"],
        case["write_logits"],
        case["retention_logits"],
    )
    read(case["streams"], case["norm"], case["read_factors"], case["output"])
    ttnn.synchronize_device(device)
    write(case["streams"], case["update"], case["write_factors"], case["retention"])
    ttnn.synchronize_device(device)
    read_actual = ttnn.to_torch(_first_device_tensor(case["output"])).reshape(1, HIDDEN)
    write_actual = ttnn.to_torch(_first_device_tensor(case["streams"])).reshape(3, HIDDEN)
    read_pcc = _pcc(read_expected, read_actual)
    write_pcc = _pcc(write_expected, write_actual)
    read_max = (read_expected - read_actual.float()).abs().max().item()
    write_max = (write_expected - write_actual.float()).abs().max().item()
    print(f"NANO_RESIDUAL_CORRECTNESS read_pcc={read_pcc:.9f} write_pcc={write_pcc:.9f}")
    print(f"NANO_RESIDUAL_MAX_ABS read={read_max:.7f} write={write_max:.7f}")
    assert read_pcc > 0.999
    assert write_pcc > 0.999
    assert read_max < 0.03
    assert write_max < 0.01

    # Exercise the reusable hybrid on an independent, unmodified stream tensor.
    hybrid = NanoResidualPrograms(
        _to_device(case["streams_torch"], device),
        case["norm"],
        _to_device(torch.zeros(1, HIDDEN, dtype=torch.bfloat16), device),
        case["read_factors"],
        case["write_factors"],
        case["retention"],
    )
    hybrid_result = hybrid.read()
    hybrid_actual = ttnn.to_torch(_first_device_tensor(hybrid_result)).reshape(1, HIDDEN)
    hybrid_pcc = _pcc(read_expected, hybrid_actual)
    hybrid_max = (read_expected - hybrid_actual.float()).abs().max().item()
    print(f"NANO_RESIDUAL_HYBRID pcc={hybrid_pcc:.9f} max_abs={hybrid_max:.7f}")
    assert hybrid_pcc > 0.999
    assert hybrid_max < 0.03
    ttnn.deallocate(hybrid_result)


def _benchmark(device, case, iterations=20):
    # Use separate tensors for the baseline and the in-place fused write.
    baseline_streams = _to_device(case["streams_torch"], device)
    read_factors = case["read_factors"]
    write_factors = case["write_factors"]
    retention = case["retention"]
    fused = NanoResidualPrograms(
        case["streams"], case["norm"], case["output"], read_factors, write_factors, retention
    ).bind_update(case["update"])

    def run_read_baseline():
        return _baseline_read(baseline_streams, case["norm"], read_factors)

    def run_read_fused():
        return fused.read()

    def run_write_baseline():
        return _baseline_write(baseline_streams, case["update"], write_factors, retention)

    def run_write_fused():
        return fused.write()

    def measure(name, fn, allocates):
        previous = None
        for _ in range(3):
            previous = fn()
            if allocates and previous is not None:
                ttnn.deallocate(previous)
                previous = None
        ttnn.synchronize_device(device)
        started = time.perf_counter()
        for _ in range(iterations):
            result = fn()
            if allocates:
                if previous is not None:
                    ttnn.deallocate(previous)
                previous = result
        ttnn.synchronize_device(device)
        elapsed_us = (time.perf_counter() - started) * 1e6 / iterations
        if allocates and previous is not None:
            ttnn.deallocate(previous)
        print(f"NANO_RESIDUAL_BENCH {name}_us={elapsed_us:.2f}")
        return elapsed_us

    baseline_read_us = measure("chained_read", run_read_baseline, True)
    fused_read_us = measure("fused_read", run_read_fused, True)
    baseline_write_us = measure("chained_write", run_write_baseline, True)
    fused_write_us = measure("fused_write", run_write_fused, False)
    print(
        f"NANO_RESIDUAL_SPEEDUP read={baseline_read_us / fused_read_us:.2f}x "
        f"write={baseline_write_us / fused_write_us:.2f}x"
    )
    ttnn.deallocate(baseline_streams)


def test_prepare_factors_from_randomized_logits():
    generator = torch.Generator().manual_seed(19)
    read_logits = torch.randn(3, generator=generator)
    write_logits = torch.randn(3, generator=generator)
    retention_logits = torch.randn(3, generator=generator)
    read = prepare_read_factors(read_logits.tolist())
    write, retention = prepare_write_factors(write_logits.tolist(), retention_logits.tolist())
    torch.testing.assert_close(torch.tensor(read), torch.sigmoid(read_logits), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(torch.tensor(write), 2 * torch.sigmoid(write_logits), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        torch.tensor(retention), 1 - 0.1 * torch.sigmoid(-retention_logits), rtol=1e-6, atol=1e-6
    )


def test_nano_residual_device(device):
    case = _make_case(device)
    _check_correctness(device, case)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_nano_residual_tp4_correctness_and_benchmark(mesh_device):
    case = _make_case(mesh_device)
    _check_correctness(mesh_device, case)
    _benchmark(mesh_device, case)


def test_programs_fit_reported_resident_l1_frontier(device):
    """Mix and write fit below the full-model 288512-byte L1 allocation.

    The old mix retained 96 BF16 tiles in CB7 and ended its static CB region at
    309248 bytes, overlapping this resident buffer. Streaming those tiles
    directly to the output removes that 196608-byte allocation.
    """
    resident_address = 288512
    info = ttnn._ttnn.reports.get_device_info(device)
    headroom = resident_address - info.address_at_first_l1_cb_buffer
    resident_pages_per_bank = (info.cb_limit - headroom) // 64
    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([resident_pages_per_bank * info.l1_num_banks, 32]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    assert resident.buffer_address() == resident_address

    case = _make_case(device, seed=91)
    program = mix_program(case["streams"], case["read_factors"], case["output"])
    ttnn.generic_op([case["streams"], case["output"]], program)
    write(case["streams"], case["update"], case["write_factors"], case["retention"])
    ttnn.synchronize_device(device)

    mix_expected = (torch.sigmoid(case["read_logits"])[:, None] * case["streams_torch"].float()).sum(0)
    _, write_expected = _host_reference(
        case["streams_torch"],
        case["update_torch"],
        case["norm_torch"],
        case["read_logits"],
        case["write_logits"],
        case["retention_logits"],
    )
    mix_actual = ttnn.to_torch(_first_device_tensor(case["output"])).reshape(HIDDEN)
    write_actual = ttnn.to_torch(_first_device_tensor(case["streams"])).reshape(3, HIDDEN)
    mix_pcc = _pcc(mix_expected, mix_actual)
    write_pcc = _pcc(write_expected, write_actual)
    print(f"NANO_RESIDUAL_L1 resident={resident.buffer_address()} " f"mix_pcc={mix_pcc:.9f} write_pcc={write_pcc:.9f}")
    assert mix_pcc > 0.999
    assert write_pcc > 0.999
    ttnn.deallocate(resident)
