# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host conversion of processor pixels to uint8 with cold caches, for several read patterns, interleaved call by call.

frame 0       1 KB of every 2 KB
pairs         the two frames are equal, so channel c of a patch may come from either: 2 KB of every 4 KB, in output order"""

import statistics
import time

import torch

N, OFF = 4096, torch.tensor(128.0)


def main():
    torch.manual_seed(0)
    imgs = []
    for _ in range(12):
        f = torch.randint(0, 256, (N, 3, 1, 256)).float() / 127.5 - 1
        imgs.append(f.expand(N, 3, 2, 256).reshape(N, 1536).clone())

    def variant(pairs, rows):
        y, u = torch.zeros(rows * 768), torch.zeros(rows * 768, dtype=torch.uint8)
        out = torch.zeros(N * 768, dtype=torch.uint8)

        def run(img, keep):
            flat = img.view(-1)
            for a in range(0, N, rows):
                if pairs:
                    x = flat[a * 1536 + 256 :].as_strided((rows * 3 // 2, 512), (1024, 1))
                else:
                    x = flat[a * 1536 :].as_strided((rows * 3, 256), (512, 1))
                torch.add(OFF, x, alpha=127.5, out=y.view(x.shape))
                u.copy_(y)
                if keep:
                    out[a * 768 : (a + rows) * 768] = u
            return out

        return run

    fns = {f"{n}, {r} rows": variant(p, r) for r in (512, 256) for n, p in (("frame 0", False), ("pairs", True))}
    want = [torch.round((x.view(N, 3, 2, 256)[:, :, 0].reshape(-1) + 1) * 127.5).to(torch.uint8) for x in imgs[:2]]
    for n, f in fns.items():
        assert all(torch.equal(f(imgs[i], True), want[i]) for i in range(2)), n
    ts = {n: [] for n in fns}
    for i in range(60):
        for j, (n, f) in enumerate(fns.items()):
            end = time.perf_counter() + 0.012
            while time.perf_counter() < end:
                pass
            t = time.perf_counter()
            f(imgs[(i * 5 + j * 3) % 12], False)
            ts[n].append((time.perf_counter() - t) * 1e3)
    for n, t in ts.items():
        t.sort()
        print(
            f"CONVERT {n:<20} median {statistics.median(t):.3f}  p20 {t[len(t) // 5]:.3f}  min {t[0]:.3f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
