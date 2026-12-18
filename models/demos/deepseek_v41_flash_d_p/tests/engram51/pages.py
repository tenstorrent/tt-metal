# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic-only: place every addressed checkpoint page at its full-table device address."""
import os
import time
from pathlib import Path

import numpy as np
import torch


def prepare(cache: Path) -> None:
    # Allocate one real page per unique (owner, local page), in host cache only.
    for layer, n in [(1, 384006168), (14, 384016682)]:
        nc = (n + 31) // 32
        source = np.memmap(cache / f"1017-L{layer}.bin", dtype="uint8", mode="r", shape=(n, 272))
        ids = np.unique(
            np.concatenate(
                [
                    torch.load(cache / f"{case}{layer}.pt", weights_only=True, mmap=True)["indices"].numpy().ravel()
                    for case in ("first", "resume", "continue", "repeat")
                ]
            )
        )
        pages = [np.unique(ids[ids // nc == q] % nc // 64) for q in range(32)]
        cap = max(map(len, pages))
        tmp = cache / f"pages{layer}.tmp"
        host = np.lib.format.open_memmap(tmp, mode="w+", dtype="uint8", shape=(32, cap, 64 + 17408))
        for q, local in enumerate(pages):
            host[q, :, 0:4].view("uint32").fill(0xFFFFFFFF)
            m = len(local)
            host[q, :m, 0:4].view("uint32")[:, 0] = local
            rows = q * nc + 64 * local[:, None] + np.arange(64)
            host[q, :m, 64:] = source[rows.clip(max=n - 1)].reshape(m, -1)
        host.flush()
        tmp.replace(cache / f"pages{layer}.npy")
        print(layer, cap, host.nbytes, flush=True)


def upload(cache, table, monkeypatch):
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import engram_device as ed

    start = time.monotonic()
    host = torch.from_numpy(np.load(cache / f"pages{table.layer}.npy", mmap_mode="c")).view(torch.int32)
    assert host.shape[0] == 32 and host.shape[2] == ed.PAGE_WORDS + 16
    src = ed._COPY.replace("src, ROW_PAGE", "src, ROW_PAGE + 64")
    src = src.replace(
        "noc_async_read(S.get_noc_addr(p), buf, ROW_PAGE);",
        """
        noc_async_read(S.get_noc_addr(p), buf, 64);
        noc_async_read_barrier();
        const uint32_t page = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
        if (page >= p0) continue;
        noc_async_read(S.get_noc_addr(p, 64), buf, ROW_PAGE);""",
    ).replace("D.get_noc_addr(p0 + p)", "D.get_noc_addr(page)")
    assert "page >= p0" in src and "D.get_noc_addr(page)" in src
    with monkeypatch.context() as scope:
        scope.setattr(ed, "_COPY", src)
        for block in host.split(4096, dim=1):
            shards = [ttnn.from_torch(b.view(1, 1, *b.shape), dtype=ttnn.int32) for b in block]
            tmp = ttnn.to_device(ttnn.from_host_shards(shards, table.mesh.shape), table.mesh, ttnn.DRAM_MEMORY_CONFIG)
            ed._Copy(table.mesh)(tmp, table.tensor, block.shape[1], table.pages)
            ttnn.deallocate(tmp)
        ttnn.synchronize_device(table.mesh)
    return time.monotonic() - start


if __name__ == "__main__":
    prepare(Path(os.environ["C"]))
