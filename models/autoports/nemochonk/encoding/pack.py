# SPDX-License-Identifier: Apache-2.0
"""Physical split MXFP4 bank streams and their inverse. CPU only."""

import argparse
import tempfile
import time
from pathlib import Path

import torch

from ..reference import fp32
from ..reference.dual_format import components, restore

GROUP = 64
SHAPE = (1, 4, GROUP * 96 * 8, 224)


def group(raw, wi, start):
    """Each logical uint32 row is one 896-byte DRAM page, striped over the eight banks."""
    dst = torch.empty(SHAPE, dtype=torch.int32)
    view = dst.view(torch.uint8).reshape(4, GROUP, 96, 8, 896)
    for i in range(0, GROUP, 4):
        names = [f"experts.{n}.w{wi+1}.weight" for n in range(start + i, start + i + 4)]
        codes = torch.cat([raw(name) for name in names])
        scales = torch.cat([raw(name + "_scale") for name in names])
        high, low = components(codes, scales)

        def split(x):
            # W1 splits output rows across chips, W2 splits input columns.
            if wi == 0:
                x = x.view(4, 4, 8, 96, -1).transpose(0, 1)
            else:
                x = x.view(4, 8, 3, 4, 32, -1).permute(3, 0, 1, 2, 4, 5)
            return x.reshape(4, 4, 8, -1)

        merged = torch.cat([split(high), split(low)], -1)
        view[:, i : i + 4].copy_(merged.view(4, 4, 8, 96, 896).transpose(2, 3))
    return dst


def decode_rank(t, wi, selected):
    k = 32 if wi else 24
    bs = t.contiguous().view(torch.uint8).view(GROUP, 96, 8, 896)[selected]
    byte = bs.transpose(1, 2).reshape(len(selected) * 8, 96 * 896)
    a, b = byte.split((96 * 576, 96 * 320), dim=-1)
    value = restore(a.reshape(-1, k, 576), 4) + restore(b.reshape(-1, k, 320), 2)
    return value.view(len(selected), -1, 32 * k)


def cached_group(cache, index, raw, wi, start):
    if not cache:
        return group(raw, wi, start)
    path = Path(cache) / f"split_v1_{index}_{wi}_{start}.bin"
    size = 4 * GROUP * 96 * 8 * 224
    if not path.is_file():
        value = group(raw, wi, start)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
            value.numpy().tofile(f)
        Path(f.name).replace(path)
        return value
    assert path.stat().st_size == size * 4
    return torch.from_file(str(path), size=size, dtype=torch.int32).view(SHAPE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    ckpt = fp32.Checkpoint(fp32.snapshot_path())
    t = time.monotonic()
    for index in args.layers:

        def raw(key):
            return ckpt.raw(f"layers.{index}.{key}")

        for wi in (0, 1):
            for start in range(0, 512, GROUP):
                data = cached_group(args.cache, index, raw, wi, start)
                check = [0, 31, 63]
                decoded = torch.cat([decode_rank(shard, wi, check) for shard in data[0]], dim=wi + 1)
                for x, n in zip(decoded, check):
                    key = f"experts.{start+n}.w{wi+1}.weight"
                    assert torch.equal(x, fp32.unpack(raw(key), raw(key + "_scale")))
            print(index, wi, "verified", round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main()
