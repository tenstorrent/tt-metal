"""Time the primitives that could write the gathered blocks straight into the final table."""
import mmap
import sys
import time

import numpy as np
import torch

N, HEAD, W = 79872, 128, 40
torch.set_num_threads(int(sys.argv[1]))
src = torch.randn(700, W)
idx = torch.randint(0, 700, (N,))
warm = torch.empty(N, HEAD).fill_(1)


def t(name, f, n=7):
    ts = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        ts.append(time.perf_counter() - a)
    print(f"threads {sys.argv[1]} {name}: min {min(ts)*1e3:.2f} ms median {sorted(ts)[n//2]*1e3:.2f} ms")


def huge():
    m = mmap.mmap(-1, N * HEAD * 4)
    m.madvise(mmap.MADV_HUGEPAGE)
    return torch.frombuffer(m, dtype=torch.float32).view(N, HEAD).fill_(1)


t("fresh ones [N,128]", lambda: torch.ones(N, HEAD))
t("fresh empty+fill", lambda: torch.empty(N, HEAD).fill_(1))
t("mmap hugepage fill", huge)
t("warm fill", lambda: warm.fill_(1))
t("gather fresh [N,W]", lambda: src.index_select(0, idx))
t("gather out=warm slice", lambda: torch.index_select(src, 0, idx, out=warm[:, :W]))
t("assign warm slice", lambda: warm[:, :W].copy_(src.index_select(0, idx)))
wn, sn, inn = warm.numpy(), src.numpy(), idx.numpy()
t("np.take out=warm slice clip", lambda: np.take(sn, inn, axis=0, out=wn[:, :W], mode="clip"))
ok = torch.equal(warm[:, :W], src[idx])
print("slice holds the gather:", ok)
