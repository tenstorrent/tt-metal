# SPDX-License-Identifier: Apache-2.0
"""FP32 teacher with one disk-backed panel per token range, no full RAM residual."""
import argparse
import resource
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from corpus import examples, tekken
from fp32 import NATIVE, Carry, Checkpoint, block, save_logits, snapshot_path
from stream import wait_for_ram

GIB = 1 << 30
LIMIT = 24
PANEL = 16384
WIDTH = 3 * 3072


def spans(pattern):
    # End each stage on a sparse block, so at most one set of KV and
    # index state is needed. Reuse the same weights on consecutive panels.
    group = []
    for i, kind in enumerate(pattern):
        if kind in "M*":
            group.append(i)
        if kind == "*":
            yield tuple(group)
            group.clear()
    if group:
        yield tuple(group)


def anonymous_mib():
    with open("/proc/self/status") as f:
        return next(int(s.split()[1]) // 1024 for s in f if s.startswith("RssAnon:"))


def load(file):
    return torch.load(file, map_location="cpu", mmap=True, weights_only=True)


@torch.inference_mode()
def run(ckpt, data, prefix, output, verify):
    n = len(data["input_ids"])
    assert 0 <= prefix < n and n - prefix == 512 and n <= min(245760, ckpt.config["max_position_embeddings"])
    assert len(data["score_mask"]) == n
    if verify:
        original = load(verify / "tokens.pt")
        assert set(data) == set(original) and all(torch.equal(data[k], original[k]) for k in data)
    output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(output).free < 4 * n * WIDTH + 4 * GIB:
        raise OSError("Insufficient local space for panel file and logits")
    torch.save(data, output / "tokens.pt")
    started = time.monotonic()
    with TemporaryDirectory(dir=output) as tmp:
        path = str(Path(tmp) / "panels.bin")

        def mapped():
            # Each view is short-lived. MAP_SHARED keeps updates coherent
            # across stages while allowing the kernel to reclaim clean pages.
            return torch.from_file(path, shared=True, size=n * WIDTH, dtype=torch.float32).view(n, 3, 3072)

        pattern = ckpt.config["hybrid_layer_pattern"]
        for stage, indices in enumerate(spans(pattern)):
            states = {i: Carry(n) for i in indices}
            for start in range(0, n, PANEL):
                region = slice(start, min(n, start + PANEL))
                wait_for_ram(48)
                if stage:
                    x = mapped()[region].clone()
                else:
                    ids = data["input_ids"][region]
                    x = ckpt.raw("tok_embeddings.weight")[ids].float()[:, None].repeat(1, 3, 1)
                for i, state in states.items():
                    assert state.offset == start
                    wait_for_ram(48)
                    x = block(ckpt, i, x, state)["output"]
                    assert state.offset == region.stop and x.shape == (region.stop - start, 3, 3072)
                    if not x.isfinite().all():
                        raise FloatingPointError(f"nonfinite output at layer {i}, position {start}")
                    if verify:
                        gold = load(verify / f"layer_{i:02d}.pt")["output"]
                        assert gold.shape == (n, 3, 3072) and torch.equal(gold[region], x), i
                        del gold
                mapped()[region].copy_(x)
                if verify:
                    assert torch.equal(x, mapped()[region])
                del x
                print(
                    indices,
                    region.stop,
                    n,
                    anonymous_mib(),
                    "MiB anon",
                    round(time.monotonic() - started, 2),
                    "s",
                    flush=True,
                )
            assert all(state.offset == n for state in states.values())
            del state, states
        wait_for_ram(48)
        save_logits(ckpt, mapped(), output, prefix)
        if verify:
            expected = load(verify / "logits.pt")
            actual = load(output / "logits.pt")
            assert set(expected) == set(actual) and all(torch.equal(actual[k], expected[k]) for k in actual)
            print("all layer outputs, disk panels, positions and logits bitwise equal", flush=True)
    print("finished", n, round(time.monotonic() - started, 2), "s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--prefix-length", type=int, required=True)
    p.add_argument("--verify", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=5)
    args = p.parse_args()
    if not NATIVE:
        raise RuntimeError("Build native.so as documented in notes.md before running the long reference")
    # In addition to retaining the per-block headroom gate, cap anonymous
    # allocations for this process. Never raise an existing system limit.
    current, hard = resource.getrlimit(resource.RLIMIT_DATA)
    limit = LIMIT * GIB if current == resource.RLIM_INFINITY else min(current, LIMIT * GIB)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))
    wait_for_ram(48 + LIMIT)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    snapshot = snapshot_path()
    data = examples(tekken(snapshot), args.prefix_length)
    run(Checkpoint(snapshot, pread=True), data, args.prefix_length, args.output, args.verify)


if __name__ == "__main__":
    main()
