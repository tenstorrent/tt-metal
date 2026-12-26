# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run as a device job with python -m models.autoports.nemotron_cascade.tt.test_attention."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F


def pack_weights(w):
    q = w["q_proj.weight"].view(4, 1024, 2688)
    k, v = (w[f"{name}_proj.weight"].view(2, 128, 2688).repeat_interleave(2, 0) for name in "kv")
    return torch.cat([q, k, v], 1).transpose(1, 2), w["o_proj.weight"].T.reshape(4, 1024, 2688)


def project(mesh, weights, x, pos, table, cache):
    import ttnn

    from . import attention, layer

    def metadata(value):
        return ttnn.from_torch(
            value,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            device=mesh,
        )

    b = len(pos)
    meta = torch.full((1, 32), -1, dtype=torch.int32)
    meta[0, : 2 * b : 2] = torch.arange(b).flip(0)
    meta[0, 1 : 2 * b : 2] = torch.tensor(pos)
    out = layer.upload(mesh, torch.zeros(4, 32, 2688), True)
    src = layer.upload(mesh, F.pad(x, (0, 0, 0, 32 - b)))
    layer.run(
        mesh,
        b,
        "ATTENTION",
        40,
        src,
        *weights,
        out,
        metadata(meta),
        metadata(table),
        cache,
        attention.cbs(),
        attention.unpack_modes(),
    )
    return torch.stack([ttnn.to_torch(t).view(32, -1)[:b].float() for t in ttnn.get_device_tensors(out)])


def real_layer(mesh, index, goldens, tokens):
    from . import attention, layer

    print(f"Real attention {index} positions 0..{tokens-1}", flush=True)
    hidden = torch.load(goldens, mmap=True, weights_only=True)["hidden"]
    x = hidden[index, :tokens]
    residual = hidden[index + 1, :tokens] - x
    gamma, w = layer.Weights().layer(index)
    up, down = pack_weights(w)
    weights = (layer.upload(mesh, gamma.expand(32, -1)), layer.upload(mesh, up, True), layer.upload(mesh, down, True))
    cache = attention.prepare(mesh, (tokens + 127) // 128 + 1, 128)
    table = torch.zeros(1, 8192, dtype=torch.int32)
    table[0, : (tokens + 127) // 128] = torch.arange((tokens + 127) // 128, 0, -1)
    outputs = []
    for i in range(tokens):
        y = project(mesh, weights, x[i : i + 1], [i], table, cache).sum(0)
        if i in (0, 1, 15, 16, 31, 32, 63, tokens - 1):
            print(f"position={i} y={y[0,:4]} ref={residual[i,:4]}", flush=True)
        outputs.append(y)
    y = torch.cat(outputs)
    layer.check(y, residual)
    layer.check(y + x, hidden[index + 1, :tokens])
    return y.view(torch.int32)


def synthetic(mesh, batch, position, every_row):
    import ttnn

    from . import layer

    print(f"Synthetic B={batch}, max position={position}", flush=True)
    # Exact one-hot projections isolate attention from quantization of
    # projection weights and RMSNorm. ±1 inputs have unit RMS.
    x = torch.randint(0, 2, (batch, 2688)).float() * 2 - 1
    up = torch.eye(2688, 1280).expand(4, -1, -1)
    down = torch.eye(1024, 2688).expand(4, -1, -1)
    weights = (layer.upload(mesh, torch.ones(32, 2688)), layer.upload(mesh, up, True), layer.upload(mesh, down, True))
    positions = [max(0, position - 17 * i) for i in range(batch)]
    lengths = [p // 128 + 1 for p in positions]
    pages = sum(lengths)
    if pages > 8224:
        raise ValueError("Synthetic test exceeds the 1M shared cache budget")
    order = torch.randperm(pages)
    table = torch.zeros(batch, 8192, dtype=torch.int32)
    for i, ids in enumerate(order.split(lengths)):
        table[i, : len(ids)] = ids
    cache = [torch.randn(pages, 128, 128, dtype=torch.bfloat16) for _ in range(2)]
    gold = []
    for i, p in enumerate(positions):
        for c in cache:
            c[table[i, p // 128], p % 128 :] = float("nan")
        q = x[i, :1024].view(8, 128)
        k, v = [
            torch.cat([c[table[i, : lengths[i]]].flatten(0, 1)[:p].float(), x[i, offset : offset + 128].view(1, 128)])
            for c, offset in zip(cache, (1024, 1152), strict=True)
        ]
        gold.append(F.scaled_dot_product_attention(q, k, v).flatten())
    kv = [layer.upload(mesh, c) for c in cache]
    result = project(mesh, weights, x, positions, table, kv)
    for rank in result:
        layer.check(rank[:, :1024], torch.stack(gold))
        assert not rank[:, 1024:].count_nonzero()
    if batch > 1:
        for i in range(batch if every_row else 1):
            solo = project(mesh, weights, x[i : i + 1], positions[i : i + 1], table[i : i + 1], kv)
            torch.testing.assert_close(result[:, i : i + 1], solo, rtol=0, atol=0)
            assert torch.equal(result[:, i : i + 1].view(torch.int32), solo.view(torch.int32))
        print("Rows exactly matching B1", batch if every_row else 1, flush=True)
    for buf, offset in zip(kv, (1024, 1152), strict=True):
        host = ttnn.to_torch(ttnn.get_device_tensors(buf)[0])
        for i, p in enumerate(positions):
            torch.testing.assert_close(
                host[table[i, p // 128], p % 128].float(), x[i, offset : offset + 128], rtol=0, atol=0
            )
    return result.view(torch.int32)


def comparison_kernels(original, revision):
    """Compare only the attention mixer with an earlier compatible snapshot."""
    root = Path(os.environ["TT_METAL_HOME"])
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], cwd=root, text=True
    ).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root, check=True)
    directory = Path.cwd() / "gqa-baseline"
    shutil.copytree(original, directory)
    for name in ("attention_reader.hpp", "attention_writer.hpp", "attention_compute.hpp", "attention_state.hpp"):
        source = f"{commit}:models/autoports/nemotron_cascade/tt/kernels/{name}"
        (directory / name).write_bytes(subprocess.check_output(["git", "show", source], cwd=root))
    print("Baseline mixer", commit, flush=True)
    return directory


def main():
    import ttnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="*", type=int, default=[5])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--goldens", type=Path, default=Path("/tmp/cascade-reference/short.pt"))
    parser.add_argument("--positions", nargs="*", type=int, default=[128, 379, 8192, 32768])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--every-row", action="store_true")
    parser.add_argument("--extra-cases", nargs="+", default=[], metavar="BATCH,POSITION")
    parser.add_argument("--profile", nargs="+", type=int)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--pair", action="store_true", help="Isolate eight-row and paired SFPU arithmetic")
    parser.add_argument("--against", help="A local ancestor with the same CB layout and compatible headers")
    args = parser.parse_args()
    if args.profile:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    torch.set_num_threads(2)
    torch.manual_seed(794)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000 if args.profile else 16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        print(
            "NoC0 worker diagonal",
            [mesh.worker_core_from_logical_core(ttnn.CoreCoord(i, i)) for i in range(10)],
            flush=True,
        )
        from . import layer

        original = layer.KERNELS
        baseline = None
        if args.against and not (args.layers or args.positions or args.extra_cases):
            raise ValueError("Select at least one bitwise comparison")
        variants = [comparison_kernels(original, args.against), original] if args.against else [original]
        if args.pair:
            assert args.against is None and (args.layers or args.positions or args.extra_cases)
            for i in (1, 3):
                target = Path.cwd() / f"gqa-pair-{i}"
                shutil.copytree(original, target)
                kernel = target / "attention_compute.hpp"
                kernel.write_text(f"#define CASCADE_GQA_PAIR {i}\n" + kernel.read_text())
                variants.append(target)
        for variant in variants:
            layer.KERNELS = variant
            print("Mixer kernels", variant, flush=True)
            torch.manual_seed(794)
            values = []
            for index in args.layers:
                values.append(real_layer(mesh, index, args.goldens, args.tokens))
            for position in args.positions:
                values.append(synthetic(mesh, args.batch, position, args.every_row))
            for case in args.extra_cases:
                batch, position = map(int, case.split(","))
                if not (1 <= batch <= 16 and 0 <= position < 1048576):
                    raise ValueError("Synthetic case exceeds the served range")
                values.append(synthetic(mesh, batch, position, args.every_row))
            if args.profile:
                from .profile_layer import profile

                source = torch.load(args.goldens, weights_only=True, mmap=True)
                weights = layer.Weights()
                for batch in sorted({1, args.batch}):
                    for context in args.profile:
                        torch.manual_seed(502)
                        profile(mesh, weights, source, 5, batch, args.reps, False, context=context)
            if baseline is None:
                baseline = values
            else:
                for a, b in zip(baseline, values, strict=True):
                    assert torch.equal(a, b), int(torch.count_nonzero(a != b))
                print("Bitwise baseline match", variant, flush=True)
        layer.KERNELS = original
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
