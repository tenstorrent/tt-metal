# SPDX-License-Identifier: Apache-2.0
"""Run DSA alone with the same boundary semaphore protocol as the full layer."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..dense import args, flat, ring
from ..probe import traced_us
from . import KERNELS, bind
from . import cache as kv_format


def compare(name, actual, expected):
    x = actual.float().flatten()
    y = expected.float().flatten()
    rel = (x - y).norm() / y.norm()
    gain = x.dot(y) / y.dot(y)
    pcc = torch.corrcoef(torch.stack([x, y]))[0, 1]
    print(f"{name} PCC={pcc:.7f} rel={rel:.6g} gain={gain:.6g} first={x[:4].tolist()} expected={y[:4].tolist()}")
    return bool(pcc > 0.999 and rel < 0.04 and abs(gain - 1) < 0.02)


def projections(x, w):
    def ln(t, key):
        f = "indexer." + key
        return F.layer_norm(t, (t.shape[-1],), w(f + ".weight"), w(f + ".bias"), 1e-6)

    q = F.linear(x, w("wq.weight")).reshape(-1, 16, 256)
    kv = torch.cat([F.linear(x, w("w" + letter + ".weight")) for letter in "kv"], -1)
    iq = F.linear(ln(x, "q_input_norm"), w("indexer.wq_b.weight")).reshape(-1, 4, 128)
    ik = ln(F.linear(x, w("indexer.wk.weight")), "k_norm")
    mix = F.linear(x, w("indexer.weights_proj.weight"))
    return q, kv, iq, ik, mix


def pack_cache(kv):
    """Pair adjacent slots and encode the raw BFP8_B tile without a permutation."""
    rows = kv.shape[0]
    if rows > 16384:
        return torch.cat([pack_cache(x) for x in kv.split(16384)])
    vals = kv.float().nan_to_num().reshape(-1, 16)
    maximum = vals.abs().amax(1)
    exponent = torch.frexp(maximum).exponent - 1
    shared = torch.where(maximum == 0, 0, exponent + 127).to(torch.uint8).reshape(rows // 2, 64)
    # The precise Blackhole packer resolves halfway cases away from zero,
    # as in the Metal LLK Hadamard golden. The host encoder uses ties to even.
    units = torch.ldexp(vals.abs(), 6 - exponent[:, None])
    rounded = units.round() if kv_format.TIES_EVEN else (units + 0.5).floor()
    quantized = rounded.clamp_max(127).to(torch.uint8)
    negative = (vals < 0) & (quantized != 0)
    signed = (quantized | (negative.to(torch.uint8) << 7)).reshape(rows // 2, 1024)
    return torch.cat((shared, signed), 1).view(torch.int32)


def extend(source, rows):
    # No precomputed long-layer goldens are required for the sparse kernel
    # stress test. Preserve real rows, then add distinct noisy cache rows.
    if rows <= len(source):
        return source
    x = torch.empty((rows, source.shape[1]), dtype=torch.bfloat16)
    sigma = source.std(0) * 0.1
    x[: len(source)] = source
    for i in range(len(source), rows, 8192):
        a = x[i : i + 8192]
        a.copy_(source[torch.arange(i, i + len(a)) % len(source)] + torch.randn(a.shape) * sigma)
    return x


def cache_rows(packed):
    """Expose per-slot bytes for masked write checks, without rounding any cache bits."""
    raw = packed.contiguous().view(torch.uint8).reshape(-1, 1088)
    return torch.cat((raw[:, :64].reshape(-1, 32), raw[:, 64:].reshape(-1, 512)), dim=1)


def unpack_rows(rows):
    exponent = rows[:, :32].int().repeat_interleave(16, dim=1)
    data = rows[:, 32:]
    magnitude = torch.ldexp((data & 127).float(), exponent - 133)
    return torch.where((data & 128) != 0, -magnitude, magnitude)


def seed_cache(model, cache, ckpt, folder, rt):
    """Seed all DSA layers with real short projections followed by noisy rows."""
    torch.manual_seed(9123)
    for i, kind in enumerate(model.pattern):
        if kind != "*":
            continue
        kv, ik, _ = cache[i]
        gold = torch.load(folder / f"layer_{i:02d}.pt", weights_only=True, map_location="cpu", mmap=True)
        _, data, _, keys, _ = projections(gold["attention_input"], lambda k: ckpt(f"layers.{i}.attention." + k))
        slots = ik.shape[0]
        compressed = kv.shape[-1] == 272
        assert kv.shape[0] * (2 if compressed else 1) == slots
        host = extend(data, slots)[:slots].bfloat16()
        rt.put(kv, pack_cache(host) if compressed else host)
        del host
        rt.put(ik, kv_format.pack_index(extend(keys, slots)[:slots].bfloat16()))
        if compressed:
            rt.sync()
            print(f"seeded compressed DSA layer {i} ({slots} rows)", flush=True)
    rt.sync()
    print("seeded KV with short reference projections and noisy continuation")


def run(
    mesh, inputs, w, gold, positions, block, timing, ties=False, dump=False, compressed=False, index_mode=None, groups=1
):
    batch = len(positions)
    q, kv, iq, ik, mix = inputs
    rows = max(positions) + 1
    assert rows > 0
    if rows > len(q):
        print("Using extended synthetic caches beyond real position", len(q) - 1)
    kv = extend(kv, rows)
    ik = extend(ik, rows)
    if ties:
        mix = torch.zeros_like(mix)
    n = -(-rows // block)
    perm = torch.randperm(batch * n).reshape(batch, n)
    table = F.pad(perm, (0, -n % 16)).int()
    pos = F.pad(torch.tensor(positions, dtype=torch.int32), (0, -batch % 16), value=-1)[None]
    slots = (perm[:, :, None] * block + torch.arange(block)).flatten(1)
    cache = torch.full((perm.numel() * block, 512), torch.nan, dtype=torch.bfloat16)
    keys = torch.full((len(cache), 128), torch.nan, dtype=torch.bfloat16)
    expected = []
    reference_ids = {}
    reference_scores = {}
    vectors = []
    for user, p in enumerate(positions):
        if p == -1:
            vectors.append(torch.zeros(4, 2240))
            expected.append(torch.zeros(16, 256))
            continue
        past = slots[user, :p]
        cache[past] = kv[:p].bfloat16()
        keys[past] = ik[:p].bfloat16()
        r = p % len(q)
        v = torch.cat((kv[p], iq[r].flatten(), ik[p], F.pad(mix[r], (0, 60))))
        vectors.append(torch.cat([q[r].reshape(4, 1024), v.expand(4, -1)], dim=1))
        chosen = kv[: p + 1]
        if p >= 2048:
            scores = (iq[r].bfloat16().float() @ ik[: p + 1].bfloat16().float().T).relu()
            scores = mix[r].bfloat16().float() @ scores
            ids = scores.argsort(descending=True, stable=True)[:2048]
            reference_ids[user] = ids
            reference_scores[user] = scores
            chosen = kv[ids]
        k, value = chosen.bfloat16().float().chunk(2, -1)
        attention = (q[r].bfloat16().float() @ k.T / 16).softmax(-1)
        expected.append(attention @ value)

    pages = -(-(batch * 2240) // 1024)
    buf = torch.stack([ring.flat_to_tile_rows(row, pages) for row in torch.stack(vectors, dim=1)])[:, None]
    vectors_tt = ttnn.from_torch(
        buf,
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ring.flat_memory_config(mesh, 3072, pages),
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    out = flat(mesh, batch)

    def upload(x):
        host = ttnn.from_torch(
            x,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.int32 if x.dtype == torch.int32 else ttnn.bfloat16,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

        return ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    state = list(map(upload, (pos, table, pack_cache(cache) if compressed else cache, kv_format.pack_index(keys))))
    selected = upload(torch.full((batch, 2048), -1, dtype=torch.int32))
    addrs = [vectors_tt.buffer_address() + offset * 2 for offset in (0, 1024, 1280, 1536, 2048, 2176)]
    trace = [upload(torch.zeros(batch, -(-rows // 32), 32, dtype=torch.int32))] if dump else []
    part = bind(
        mesh,
        [],
        *addrs,
        out.buffer_address(),
        *state,
        block,
        batch=batch,
        selected=selected,
        score_trace=trace[0] if dump else None,
        index_mode=index_mode,
        groups=groups,
    )
    core = ttnn.CoreCoord(0, 1)
    send = ttnn.KernelDescriptor(
        kernel_source=str(KERNELS / "check_boundary.cpp"),
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        compile_time_args=[groups],
        runtime_args=args(core, part.leaders),
        config=ttnn.ReaderConfigDescriptor(),
    )

    def build():
        return ttnn.ProgramDescriptor(kernels=[send, *part.kernels], cbs=part.cbs, semaphores=part.semaphores)

    program = part.exchange.program(build) if part.exchange else build()

    def op():
        ttnn.generic_op([vectors_tt, *state, selected, *trace, out], program)

    print(f"positions {positions}, block {block}")
    op()

    def result():
        heads = [
            ring.tile_rows_to_flat(ttnn.to_torch(t), 1024 * batch).reshape(batch, 4, 256)
            for t in ttnn.get_device_tensors(out)
        ]
        return torch.cat(heads, 1).float()

    got = result()
    ok = True
    if reference_ids:
        rank_ids = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(selected)]
        assert all(torch.equal(rank_ids[0], idx) for idx in rank_ids[1:])
        for user, ids in reference_ids.items():
            device_ids = rank_ids[0][user].long()
            if dump:
                raw = ttnn.to_torch(ttnn.get_device_tensors(trace[0])[0])
                s = raw[user].flatten()[: positions[user] + 1].view(torch.float32)
                expected_scores = reference_scores[user]
                print("device scores", s[:16].tolist(), "reference", expected_scores[:16].tolist())
                print(
                    "score range",
                    s.min().item(),
                    s.max().item(),
                    "score error",
                    (s - expected_scores).abs().max().item(),
                )
                print(
                    "device sort overlap",
                    torch.isin(s.argsort(descending=True, stable=True)[:2048], device_ids).sum().item(),
                )
                projected_mix = (
                    (iq[positions[user] % len(q)].bfloat16().float() @ ik[: len(s)].bfloat16().float().T).relu().T
                )
                print(
                    "fitted mix",
                    torch.linalg.lstsq(projected_mix, s).solution.tolist(),
                    "reference mix",
                    mix[positions[user] % len(q)].bfloat16().tolist(),
                )
            assert len(device_ids.unique()) == 2048 and 0 <= device_ids.min() and device_ids.max() <= positions[user]
            overlap = int(torch.isin(ids, device_ids).sum())
            print(f"row {user} indexer overlap {overlap}/2048 first {device_ids[:8].tolist()}")
            ok &= overlap >= (2048 if ties else 2044)
    for user, p in enumerate(positions):
        if p < 0:
            ok &= bool((got[user] == 0).all())
            continue
        ok &= compare(f"row {user} attention", got[user], expected[user])
        projected = F.linear(got[user].flatten(), w("wo.weight"))
        target = (
            gold["attention_output"][p]
            if p < len(q) and not ties
            else F.linear(expected[user].flatten(), w("wo.weight"))
        )
        ok &= compare(f"row {user} projected", projected, target)
        slot = slots[user, p]
        cache[slot] = kv[p].bfloat16()
        keys[slot] = ik[p].bfloat16()
    for device_cache, target in zip(
        state[2:], (pack_cache(cache) if compressed else cache, kv_format.pack_index(keys))
    ):
        for rank in ttnn.get_device_tensors(device_cache):
            torch.testing.assert_close(ttnn.to_torch(rank), target, rtol=0, atol=0, equal_nan=True)
    print("cache checks passed")
    if timing and ok:
        t = traced_us(mesh, op, group=4)
        print(f"trace {t:.3f} us")
        torch.testing.assert_close(result(), got, rtol=0, atol=0)
    assert ok
    return got, rank_ids[0] if reference_ids else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 17, 32, 235, 511])
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--ties", action="store_true")
    parser.add_argument("--dump-scores", action="store_true")
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument(
        "--index-mode",
        choices=(
            "base",
            "packed",
            "window",
            "dual",
            "dual_filter",
            "dual_prefix",
            "dual_query",
            "dual_group",
            "dual_tags",
            "group_tags",
            "tp",
            "shared",
            "tp_shared",
            "owners",
        ),
    )
    parser.add_argument("--groups", type=int, choices=(1, 4), default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--compare-groups", action="store_true")
    a = parser.parse_args()
    a.positions *= a.repeat
    if a.index_mode == "owners":
        assert a.batch and len(a.positions) == 16
        a.groups = 4
    torch.set_num_threads(4)
    torch.manual_seed(27)
    ckpt = Checkpoint(snapshot_path())
    gold = torch.load(a.goldens / f"layer_{a.layer:02d}.pt", weights_only=True, map_location="cpu")

    def w(key):
        return ckpt(f"layers.{a.layer}.attention." + key)

    inputs = projections(gold["attention_input"], w)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        cases = [a.positions] if a.batch else [[p] for p in a.positions]
        for case in cases:
            seed = torch.get_rng_state()
            results = []
            for groups in (1, 4) if a.compare_groups else (a.groups,):
                torch.set_rng_state(seed)
                print("groups", groups)
                results.append(
                    run(
                        mesh,
                        inputs,
                        w,
                        gold,
                        case,
                        a.block,
                        a.timing,
                        a.ties,
                        a.dump_scores,
                        a.compressed,
                        "dual" if a.index_mode == "owners" and groups == 1 else a.index_mode,
                        groups,
                    )
                )
            if a.compare_groups:
                torch.testing.assert_close(results[1], results[0], rtol=0, atol=0)
                print("parallel group outputs and selected IDs match exactly")
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
