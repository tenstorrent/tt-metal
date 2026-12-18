# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate propagated historical error using an unmodified TT continuation at a page boundary."""

import os
from pathlib import Path

import torch

from ..reference.metrics import compare
from ..tt.attention.packing import half_rhs
from ..tt.decoder.variants import paired_visits
from ..tt.hybrid_layout import BLOCK, GROUPS, WINDOW


def pack(history, paired, half):
    """FP32 [kind,token,head,d] to BF16 storage words [rank,page,plane,row,d]."""
    kinds, rows, heads, d = history.shape
    if (kinds, heads, d) != (2, 8, 128) or rows == 0 or not torch.isfinite(history).all():
        raise ValueError("Expected finite full-rank KV history")
    skip = (-rows) % BLOCK
    if skip:
        history = torch.cat((history.new_zeros(2, skip, 8, 128), history), 1)
    x = history.reshape(2, -1, BLOCK, 4, 2, 128).permute(3, 1, 0, 4, 2, 5).flatten(2, 3).contiguous()
    if paired:
        high = x.bfloat16()
        return torch.cat((high, (x - high.float()).bfloat16()), 2)
    return half_rhs(x).view(torch.bfloat16) if half else x.bfloat16()


def replace(dst, indices, data, skip):
    if not 0 <= skip < BLOCK or len(indices) != data.shape[1]:
        raise ValueError("Invalid history extent")
    if indices.min() <= 0 or indices.max() >= dst.shape[1] or indices.unique().numel() != len(indices):
        raise ValueError("Invalid page assignment")
    view = dst.index_select(1, indices)
    view[:, 0, :, skip:] = data[:, 0, :, skip:]
    view[:, 1:] = data[:, 1:]
    dst.index_copy_(1, indices, view)


def check(plan, store, table, ids, length, logits, args, study=None):
    import ttnn

    assert args.corpus == "long" and length == 32768 and len(ids) - length < WINDOW
    assert length % BLOCK == 0
    pages = table(length, length + 1)[:, : length // BLOCK]
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"

    def load(file):
        return torch.load(file, weights_only=True, map_location="cpu", mmap=True)

    ref, positions, mask = [load(root / "long" / (name + ".pt")) for name in ("logits", "positions", "mask")]
    assert positions[0] == length - 1

    def run(label):
        # Position length-1 precedes all new decoder inputs. Retain
        # the measured TT logit from prefill, including in diagnostic scores.
        pieces = [logits[:1]]
        for begin in range(length, len(ids), plan.rows):
            end = min(begin + plan.rows, len(ids))
            plan.update(ids[begin:end], torch.arange(begin, end), table(begin, end)[None])
            plan.execute()
            pieces.append(plan.backbone.tail.to_host(plan.logits)[: end - begin].clone())
        got = torch.cat(pieces)
        print("history", label, compare(ref, got, positions, mask), flush=True)
        return got

    torch.testing.assert_close(run("baseline"), logits, atol=0, rtol=0)
    mesh = plan.backbone.mesh

    def read(kv):
        return torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(kv)])

    def upload(kv, storage):
        flat = storage.view(4, *kv.shape)
        source = ttnn.from_torch(
            flat.flatten(0, 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(source, kv)
        ttnn.synchronize_device(mesh)
        assert torch.equal(read(kv).view(torch.int16), flat.view(torch.int16))

    saved = []
    substitute = []
    for i, (_, kv, _, _) in enumerate(store):
        paired = i * GROUPS < paired_visits(args.variant)
        base = read(kv).reshape(4, -1, 8 if paired else 4, BLOCK, 128)
        corrected = base.clone()
        for group in range(GROUPS):
            v = i * GROUPS + group
            g = load(root / "tail32k" / f"layer_{v:02d}.pt")
            assert g["start"] == length and g["visit"] == v
            history = torch.stack((g["history_k"], g["history_v"]))
            assert history.shape[1] == length - g["history_start"]
            words = pack(history, paired, "INKLING_FP16_KV" in args.variant)
            index = pages[group, -words.shape[1] :].long()
            replace(corrected, index, words, g["history_start"] % BLOCK)
        saved.append(base)
        substitute.append(corrected)
        print("prepared", i, flush=True)
    both = None
    for local, global_ in [(True, False), (False, True), (True, True), (False, False)]:
        for i, (_, kv, _, _) in enumerate(store):
            storage = saved[i].clone()
            for group in range(GROUPS):
                enabled = global_ if group == GROUPS - 1 else local
                if enabled:
                    index = pages[group]
                    index = index[index > 0].long()
                    storage.index_copy_(1, index, substitute[i].index_select(1, index))
            upload(kv, storage)
        out = run(f"local={local},global={global_}")
        if local and global_:
            both = out
        if not local and not global_:
            torch.testing.assert_close(out, logits, rtol=0, atol=0)
    print("restored all logits exactly", flush=True)
    if study is not None:
        study(saved, substitute, pages, lambda i, data: upload(store[i][1], data), run, logits, both)


if __name__ == "__main__":
    from ..tt.wide.sweep import main

    main(check)
