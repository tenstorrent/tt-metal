# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Test alternate probability polynomials without changing model defaults or the exactness tests."""

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from . import attention_prefill, layer
from .test_attention import pack_weights
from .test_attention_prefill import measure, metadata, sdpa, test


def polynomial(original, degree):
    target = Path.cwd() / f"sdpa-degree-{degree}"
    shutil.copytree(original, target)
    code = Path(__file__).with_name("attention_poly.hpp").read_text()
    assert '#include "attention_exp.hpp"' in (target / "attention_prefill_overlap.hpp").read_text()
    (target / "attention_exp.hpp").write_text(f"#define CASCADE_EXP_DEGREE {degree}\n" + code)
    return target


def exp_kernel(original):
    """Feed exact FP32 centers through the same PACK replay, writing all four FP32 tiles."""
    directory = Path.cwd() / f"{original.name}-raw"
    shutil.copytree(original, directory)
    for reader in (True, False):
        arg, op, cb, wait, done, buf = (
            (1, "read", 10, "reserve_back", "push_back", "write")
            if reader
            else (2, "write", 13, "wait_front", "pop_front", "read")
        )
        name = "reader" if reader else "writer"
        (directory / f"attention_prefill_{name}.cpp").write_text(
            f"""#include "api/dataflow/dataflow_api.h"
void kernel_main() {{
    auto core = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> data = {{.bank_base_address = get_arg_val<uint32_t>({arg}), .page_size = 4096}};
    cb_{wait}({cb}, 4);
    for (uint32_t i = 0; i < 4; ++i) {{
        noc_async_{op}_page(core * 4 + i, data, get_{buf}_ptr({cb}) + 4096 * i);
    }}
    noc_async_{op}_barrier();
    cb_{done}({cb}, 4);
}}
"""
        )
    compute = directory / "attention_prefill_compute.cpp"
    src = compute.read_text()
    compute.write_text(
        src[: src.index('#include "attention_prefill_fused.hpp"')]
        + """
#include "attention_exp.hpp"

void kernel_main() {
    compute_kernel_hw_startup(10,5,13);
    cb_wait_front(10, 4);
    cb_reserve_back(13, 4);
    copy_init(10);
    tile_regs_acquire();
    for (uint32_t i=0;i<4;++i) {
        copy_tile(10,i,i);
    }
    tile_regs_commit();
    tile_regs_wait();
    exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, true>();
    PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, pack_exp_four, 0, VectorMode::None)));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t i=0;i<4;++i) {
        pack_tile(i,13);
    }
    tile_regs_release();
    cb_push_back(13, 4);
    cb_pop_front(10, 4);
}
"""
    )
    return directory


def raw_exp(mesh, variants):
    # 100 workers each consume four tiles. The borrowed program
    # descriptor uses its T512 CB layout. The raw kernels reference
    # only two tensor arguments, groups of four FP32 tiles each.
    values = torch.cat([torch.linspace(0, -87, 392 * 1024), -torch.logspace(2, 20, 8 * 1024)])
    x = values.view(10, 40, 32, 32).transpose(1, 2).reshape(320, 1280)
    src = layer.upload(mesh, x, dtype=ttnn.float32)
    dummy = [layer.upload(mesh, torch.zeros(32, 32)) for _ in range(4)]
    expected = values.double().exp()
    for degree, path in variants.items():
        print("Raw polynomial", degree, flush=True)
        attention_prefill.KERNELS = exp_kernel(path)
        dest = layer.upload(mesh, torch.full((416, 1024), float("nan")), dtype=ttnn.float32)
        attention_prefill.run(mesh, src, dest, dummy[:2], *dummy[2:], 512)
        outputs = [
            ttnn.to_torch(t).reshape(13, 32, 32, 32).transpose(1, 2).reshape(-1)[: len(values)]
            for t in ttnn.get_device_tensors(dest)
        ]
        assert all(torch.equal(r.view(torch.int32), outputs[0].view(torch.int32)) for r in outputs)
        result = outputs[0]
        keep = values >= -87
        diff = (result.double() - expected).abs()
        changed = int((result.bfloat16() != expected.bfloat16()).sum())
        worst = (diff[keep] / expected[keep]).amax()
        print(
            "Raw max abs",
            diff.amax().item(),
            "relative",
            worst.item(),
            "BF16 changed",
            changed,
            "/",
            len(result),
            flush=True,
        )
        assert torch.isfinite(result).all() and result.min() >= 0 and result.max() == 1
        assert not result[~keep].any()
        assert worst < (8e-6 if degree == 4 else 1e-6)


def discrepancy(result, baseline):
    changed = torch.count_nonzero(result.view(torch.int16) != baseline.view(torch.int16)).item()
    diff = result.float() - baseline.float()
    norm = (diff.norm() / baseline.float().norm()).item()
    print(f"BF16 changed {changed}/{result.numel()} relative {norm:.8g} max {diff.abs().amax().item():.8g}", flush=True)
    return changed


def sample(mesh, variants, qkv, prior, reps):
    # [ranks or 1, T, 1280], [2, ranks or 1, prefix + T, 128]
    shards, length, _ = qkv.shape
    total = prior.shape[2]
    prefix = total - length
    pages = total // 128
    indices = torch.arange(128) + length - 128 if shards == 4 else torch.linspace(0, length - 1, 8).round().long()
    expected = [sdpa(q, prior[:, rank], prefix, indices) for rank, q in enumerate(qkv)]
    table = torch.zeros(16, 8192, dtype=torch.int32)
    order = torch.randperm(pages)
    table[0, :pages] = order
    positions = torch.full((1, 32), -1, dtype=torch.int32)
    positions[0, :2] = torch.tensor([11, prefix])
    meta, block = metadata(mesh, positions), metadata(mesh, table)
    uploaded = layer.upload(mesh, qkv.reshape(-1, 1280), shards == 4)
    out = layer.upload(mesh, torch.full((shards * length, 1024), float("nan")), shards == 4)
    cache = [
        layer.upload(mesh, v.reshape(shards, pages, 128, 128)[:, order.argsort()].reshape(-1, 128, 128), shards == 4)
        for v in prior
    ]

    def step():
        attention_prefill.run(mesh, uploaded, out, cache, meta, block, length)

    baseline = None
    counts = {}
    for degree, path in variants.items():
        print(f"Prefix={prefix} T={length} exp={degree}", flush=True)
        attention_prefill.KERNELS = path
        measure(mesh, step, reps)
        result = torch.stack([ttnn.to_torch(t).view(length, 1024) for t in ttnn.get_device_tensors(out)])
        assert torch.isfinite(result).all()
        for rank, gold in enumerate(expected):
            layer.check(result[rank, indices], gold)
        if shards == 1:
            assert all(torch.equal(row.view(torch.int16), result[0].view(torch.int16)) for row in result)
        if baseline is None:
            baseline = result
        else:
            counts[degree] = discrepancy(result, baseline)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", nargs="+", type=int, choices=(4, 5), default=[5, 4])
    parser.add_argument("--reps", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(8336)
    original = attention_prefill.KERNELS
    variants = {0: original, **{d: polynomial(original, d) for d in args.degrees}}
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        raw_exp(mesh, variants)
        hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
        weights = layer.Weights()
        total = {d: 0 for d in args.degrees}
        for index in (5, 12, 19, 26, 33, 42):
            # Use the 128 real rows to synthesize a long cache, with different
            # K,V layouts per rank. This also forces large, concentrated logits.
            print("Checkpoint projection", index, flush=True)
            gamma, w = weights.layer(index)
            up, _ = pack_weights(w)
            normalized = F.rms_norm(hidden[index], (2688,), gamma.float(), eps=1e-5)
            projected = (normalized @ up.float()).bfloat16()
            shuffle = torch.cat([torch.randperm(128) for _ in range(64)])
            qkv = projected[:, shuffle, :]
            kv = qkv[:, :, 1024:].reshape(4, -1, 2, 128).permute(2, 0, 1, 3).contiguous()
            observed = sample(mesh, variants, qkv[:, -1024:], kv, 0)
            for degree, n in observed.items():
                total[degree] += n
        print("Repeated projection BF16 changes", total, "out of", 6 * 4 * 1024 * 1024, flush=True)
        for end in (131072 + 1024, 1048576):
            kv = torch.randn(2, 1, end, 128, dtype=torch.bfloat16)
            qkv = torch.randn(1, 1024, 1280, dtype=torch.bfloat16)
            kv[:, :, -1024:] = qkv[:, :, 1024:].reshape(1, 1024, 2, 128).permute(2, 0, 1, 3)
            sample(mesh, variants, qkv, kv, args.reps)
        for degree in args.degrees:
            print("Split and cache checks", degree, flush=True)
            attention_prefill.KERNELS = variants[degree]
            torch.manual_seed(614)
            for prefix, length in ((127, 128), (127, 1024), (4096, 1024), (32768, 1024)):
                test(mesh, prefix, length, 0)
            for n in (17, 65, 95, 127):
                test(mesh, 4096, n, 0, tail=(n, 1))
    finally:
        attention_prefill.KERNELS = original
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
