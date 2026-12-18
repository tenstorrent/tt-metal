# SPDX-License-Identifier: Apache-2.0
"""CPU smoke tests, runnable directly. Avoid importing any device stack."""

import argparse
from pathlib import Path

import torch
from fp32 import LOCAL, NATIVE, Carry, Checkpoint, block, recurrence, select_indices, snapshot_path, unpack
from score import compare, score


def helpers():
    torch.manual_seed(0)
    packed = torch.randint(0, 256, (320, 384), dtype=torch.uint8)
    scales = torch.randint(99, 136, (320, 24), dtype=torch.uint8)
    torch.testing.assert_close(unpack(packed, scales), unpack(packed, scales, None), rtol=0, atol=0)
    n = 100
    args = (
        torch.randn(n, 24, 128) / 128,
        torch.randn(n, 24, 3, 128) / 128**0.5,
        torch.randn(n, 24, 3, 64),
        torch.rand(n, 24),
        torch.rand(n, 24, 3),
    )
    serial = recurrence(*args, None)
    result = recurrence(*args)
    torch.testing.assert_close(result, serial)
    left, carry = recurrence(*(v[:37] for v in args))
    right, final = recurrence(*(v[37:] for v in args), initial=carry)
    torch.testing.assert_close((torch.cat([left, right]), final), result, rtol=0, atol=0)
    print("native", bool(NATIVE), "GDP max abs", [float((a - b).abs().max()) for a, b in zip(serial, result)])
    q, k, mix = torch.randn(128, 4, 128), torch.randn(2176, 128), torch.randn(128, 4)
    actual = select_indices(q, k, mix)
    for i, row in enumerate(actual):
        logits = mix[i] @ (q[i] @ k[: 2049 + i].T).relu()
        assert row.max() <= 2048 + i
        torch.testing.assert_close(logits[row].sort().values, logits.topk(2048).values.flip(0), rtol=1e-4, atol=1e-4)
    print("indexer passed")
    p = dict(positions=torch.arange(2), logits=torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
    q = dict(positions=torch.arange(2), logits=torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    stats = score(p, q, torch.tensor([False, True]))["all"]
    assert stats["top1"] == 0 and abs(stats["kl_mean"] - 0.4621171573) < 1.0e-9
    print("KL and mask passed")


@torch.inference_mode()
def check_goldens(directory):
    ckpt = Checkpoint(snapshot_path())
    x = None
    for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"]):
        if kind not in "M*":
            continue
        saved = torch.load(directory / f"layer_{i:02d}.pt", weights_only=True, mmap=True)
        if x is not None:
            assert torch.equal(x, saved["input"])
        x = saved["output"]
        if i in (0, 5, 7):
            target = saved["input"][:65]
            carry = Carry(len(target))
            pieces = []
            for chunk in target.split([1, 2, 62]):
                pieces.append(block(ckpt, i, chunk, carry)["output"])
            rel = (torch.cat(pieces) - x[:65]).norm() / x[:65].norm()
            print("layer", i, "chunked relative error", rel.item())
            assert rel < 1.0e-4
    stats = compare(directory, directory / "logits.pt")
    print("self score", stats)
    assert stats["all"]["top1"] == 1 and stats["all"]["kl_mean"] == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", type=Path, nargs="?", const=LOCAL / "short")
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    helpers()
    if args.short:
        check_goldens(args.short)
