# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 PoC. Capture valid rows before PCC gates and compare paired snapshots offline."""

from pathlib import Path

import torch


def dump_cache(root, kv, index, mesh, config, depth, length, capacity, chunk, trace_dir, layout, load_rows):
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank, rotate_index_keys, widen_probe_slot
    from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
    from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural, interleave_pe, unrotate_cache_layer

    for kind, tensor in (("index", index), ("kv", kv)):
        data, stripes = gather_cache_natural(tensor, mesh, True, 0)
        pos = blockcyclic_positions(stripes, chunk, capacity)
        for layer in range(depth):
            if kind == "index":
                slot = full_indexer_rank(config, layer)
                if full_indexer_rank(config, layer + 1) == slot:
                    continue
                raw = unrotate_cache_layer(data[slot], pos, length)
                if index.dtype == ttnn.bfloat4_b:
                    # Check the same per-slot conversion that feeds the ring scorer, including
                    # tiling and slicing, against unsliced host readback in the stored basis.
                    widened = widen_probe_slot(index[slot : slot + 1, :, :, :])
                    got, _ = gather_cache_natural(widened, mesh, True, 0)
                    torch.testing.assert_close(got[0], data[slot], atol=0, rtol=0)
                    packed = ttnn.from_torch(raw.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
                    torch.testing.assert_close(ttnn.to_torch(packed).float(), raw, atol=0, rtol=0)
                dev = rotate_index_keys(config, raw)
                ref = load_rows(trace_dir, layout, "dsa", layer, f"indexer_k_layer_{layer}", 0, length)
            else:
                dev = unrotate_cache_layer(data[layer], pos, length)
                ref = load_rows(trace_dir, layout, "kv_cache", layer, f"kv_post_transform_layer_{layer}", 0, length)
                split = config.kv_lora_rank
                ref = torch.cat([ref[:, :split], interleave_pe(ref[:, split:])], dim=1)
            assert dev.shape == ref.shape and len(dev) == length
            torch.save((dev.as_subclass(torch.Tensor).clone(), ref.clone()), root / f"{kind}_{layer}.pt")
        print(f"Saved {kind} ({len(data)} slots, {length} positions)", flush=True)
        del data


def load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def measure(value: torch.Tensor, ref: torch.Tensor):
    assert value.shape == ref.shape
    assert torch.isfinite(value).all() and torch.isfinite(ref).all()
    err = (value - ref).norm(dim=-1)
    scale = ref.norm(dim=-1)
    relative = err / scale.clamp_min(1e-12)
    x = value - value.mean()
    y = ref - ref.mean()
    return {
        "pcc": ((x * y).sum(dtype=torch.float64) / (x.norm(dtype=torch.float64) * y.norm(dtype=torch.float64))).item(),
        "nrmse": (err.norm(dtype=torch.float64) / scale.norm(dtype=torch.float64)).item(),
        "p99": relative.quantile(0.99).item(),
        "peak": relative.max().item(),
        "argmax": int(relative.argmax()),
        "equal": torch.equal(value, ref),
    }


def compare(a: Path, b: Path, depth: int, chunks: int, csv_path: Path):
    import csv

    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config

    chunk = 5120
    tokens = load(a / "tokens.pt")
    assert torch.equal(tokens, load(b / "tokens.pt")) and tokens.numel() == chunk * chunks
    rows = []
    for i in range(chunks):
        key = f"hidden_{i}.pt"
        base = load(a / key)
        cand = load(b / key)
        assert base.shape[0] == chunk
        print(f"{key}: exact={torch.equal(base, cand)}", flush=True)
    for kind in ("kv", "index"):
        halves = {
            "kv": {"latent": slice(0, 512), "rope": slice(512, 576)},
            "index": {"rope": slice(0, 64), "nope": slice(64, 128)},
        }[kind]
        for layer in range(depth):
            if kind == "index" and GLM53Config.indexer_types(depth)[layer] != "full":
                continue
            key = f"{kind}_{layer}.pt"
            base, gold = load(a / key)
            cand, gold_b = load(b / key)
            assert torch.equal(gold, gold_b) and gold.shape == (chunk * chunks, 576 if kind == "kv" else 128)
            for part, cols in halves.items():
                for i in range(-1, chunks):
                    span = slice(None) if i == -1 else slice(i * chunk, (i + 1) * chunk)
                    for pair, x, y in (("A_gold", base, gold), ("B_gold", cand, gold), ("B_A", cand, base)):
                        m = measure(x[span, cols].float(), y[span, cols].float())
                        m["argmax"] += max(i, 0) * chunk
                        rows.append(dict(kind=kind, layer=layer, chunk=i, part=part, pair=pair, **m))
            print(f"Compared {key}", flush=True)
    with csv_path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("depth", type=int)
    parser.add_argument("chunks", type=int)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    compare(args.a, args.b, args.depth, args.chunks, args.csv)


def dump_window(root, kv, index, mesh, config, depth, ordinal, chunk, hidden, verify_short=False):
    """Read one complete chunk. Each of 32 chips contributes 160 contiguous rows in natural order."""
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank, rotate_index_keys, widen_probe_slot
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host
    from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural

    def scalar(value):
        return ttnn.from_torch(
            torch.full((1, 1, 1, 1), value, dtype=torch.int64),
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    directory = root / str(ordinal)
    directory.mkdir()
    start = (ordinal - 1) * chunk
    stripes = 32
    local = chunk // stripes
    assert tuple(mesh.shape) == (8, 4) and chunk == 5120 and hidden.shape == (chunk, 6144)

    def save(name, data):
        assert data.dtype == torch.float32 and torch.isfinite(data).all()
        torch.save(data.as_subclass(torch.Tensor).clone(), directory / f"{name}.pt")

    save("hidden", hidden)
    packed = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
        kv.storage,
        scalar(0),
        scalar(start),
        first_layer=0,
        num_read_layers=depth,
        num_layers=depth,
        chunk_size_global=chunk,
        cluster_axis=0,
        tp_axis=1,
    )
    # Each chip emits [layer, local, bytes] in one flat stream. Preserve mixed
    # FP8/scale/BF16 bits until the scaled-FP8 decoder reads each field.
    data = striped_cache_to_host(packed, mesh, 0)
    assert data.dtype == torch.uint8
    data = data.reshape(stripes, depth, local, -1).transpose(0, 1).reshape(depth, chunk, -1)
    values = kv.unpack_host(data.view(torch.float8_e4m3fn)).float()
    assert values.shape == (depth, chunk, 576)
    offset = start // stripes

    def read_slot(tensor):
        # Only the tiny sample is sliced to L1, never the entire prefix.
        sliced = ttnn.slice(
            tensor, [0, 0, offset, 0], [1, 1, offset + local, 128], [1, 1, 1, 1], memory_config=ttnn.L1_MEMORY_CONFIG
        )
        result = striped_cache_to_host(sliced, mesh, 0).float()
        if tensor.dtype == ttnn.bfloat4_b:
            widened = widen_probe_slot(sliced)
            torch.testing.assert_close(striped_cache_to_host(widened, mesh, 0).float(), result, rtol=0, atol=0)
        return result

    keys = torch.cat([read_slot(t) for t in index])
    assert keys.shape == (full_indexer_rank(config, depth), chunk, 128)
    if verify_short:
        # Only the two-chunk smoke may read a whole cache to audit the window alignment.
        assert index[0].shape[2] == 2 * local
        for tensor, window in [(kv, values)] + [(t, keys[i : i + 1]) for i, t in enumerate(index)]:
            all_rows, count = gather_cache_natural(tensor, mesh, True, 0)
            assert count == stripes
            expected = all_rows.reshape(len(window), stripes, 2, local, -1)[:, :, ordinal - 1]
            torch.testing.assert_close(window, expected.reshape_as(window), rtol=0, atol=0)
    for layer in range(depth):
        save(f"kv_{layer}", values[layer])
        slot = full_indexer_rank(config, layer)
        if full_indexer_rank(config, layer + 1) != slot:
            save(f"index_{layer}", rotate_index_keys(config, keys[slot]))
    (directory / "DONE").touch()
    print(f"Captured {directory} rows [{start}, {start+chunk}), {depth} KV, {len(keys)} index slots", flush=True)
