# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ways to bring the pixels of a 1024x1024 image to the device: host conversions and transfer paths."""

import statistics
import subprocess
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em


def med(name, fn, n=25):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    print(f"UP {name:<64} {statistics.median(ts) * 1e3:8.3f} ms  min {min(ts) * 1e3:8.3f}", flush=True)
    return r


def main():
    print(
        subprocess.run(
            "lscpu | grep -E 'Model name|^CPU\\(s\\)|Flags' | cut -c1-90; lspci -d 1e52: -vv 2>/dev/null | grep -E 'LnkSta:|LnkCap:'",
            shell=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    print("threads", torch.get_num_threads(), torch.__version__, torch.backends.cpu.get_cpu_capability(), flush=True)
    n = 4096
    p = torch.randint(0, 256, (n, 3, 1, 256), dtype=torch.uint8)
    f = p.float() / 255
    f = (f - 0.5) / 0.5
    v = f.expand(n, 3, 2, 256).reshape(n, 1536).clone().view(n, 3, 2, 256)
    x = v[:, :, 0]
    want = p[:, :, 0]
    h16 = torch.zeros(n, 3, 256, dtype=torch.bfloat16)
    med("bf16 copy_", lambda: h16.copy_(x))
    y, u8 = torch.zeros(n, 3, 256), torch.zeros(n, 3, 256, dtype=torch.uint8)
    c = torch.tensor(128.0)

    def two():
        torch.add(c, x, alpha=127.5, out=y)
        u8.copy_(y)

    med("uint8, two passes", two)
    assert torch.equal(u8, want)
    for bl in (256, 512, 1024):
        yb = torch.zeros(bl, 3, 256)

        def blocks():
            for i in range(0, n, bl):
                torch.add(c, x[i : i + bl], alpha=127.5, out=yb)
                u8[i : i + bl].copy_(yb)

        med(f"uint8, two passes by {bl} rows", blocks)
        assert torch.equal(u8, want)
    med("frames equal", lambda: torch.equal(v[:, :, 0], v[:, :, 1]))

    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        for name, buf, dt in (("bf16", h16, ttnn.bfloat16), ("uint8", u8, ttnn.uint8)):
            t = ttnn.from_torch(buf.view(1, 1, n, 768), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT)
            d = ttnn.to_device(t, dev)
            for cq in (0, 1):

                def copy():
                    ttnn.copy_host_to_device_tensor(t, d, cq_id=cq)
                    ttnn.synchronize_device(dev)

                med(f"copy_host_to_device_tensor {name} cq {cq}", copy)

            def host_only():
                ttnn.copy_host_to_device_tensor(t, d)

            med(f"  the host part of it {name}", lambda: host_only())
            ttnn.synchronize_device(dev)
            med(
                f"from_torch {name}",
                lambda: ttnn.from_torch(buf.view(1, 1, n, 768), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT),
            )
            raw = buf.view(torch.uint16) if name == "bf16" else buf
            for fifo, page in ((0, 0), (1 << 20, 0), (8 << 20, 0), (16 << 20, 0), (8 << 20, 12288), (8 << 20, 49152)):
                try:
                    s = ttnn.H2DStreamService(dev, d.spec, fifo_size_bytes=fifo, max_socket_page_size_bytes=page)

                    def push():
                        s.forward_to_tensor_bytes(raw.contiguous())
                        s.barrier()

                    med(f"H2DStreamService {name} fifo {fifo >> 20} MB page {page}", push)
                    if fifo == 8 << 20:
                        med("  the host part of it", lambda: s.forward_to_tensor_bytes(raw.contiguous()))
                        s.barrier()
                        out = ttnn.to_torch(s.get_backing_tensor())
                        print("UP   data ok", torch.equal(out.view(-1).float(), buf.view(-1).float()), flush=True)
                    del push
                    del s
                except Exception as e:  # noqa: BLE001
                    print(
                        f"UP H2DStreamService {name} fifo {fifo} page {page} FAILED {type(e).__name__} {str(e)[:500]}",
                        flush=True,
                    )
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
