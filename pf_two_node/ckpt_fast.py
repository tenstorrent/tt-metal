"""P_CKPT_FAST=1: cheaper host ring checkpoints (grid + tail ckpt, `TtWindowCache.ring_host`). The adapter's `WindowRing.host_rows` reads EVERY chip's ring [192, 512] with a blocking
ttnn.to_torch (32 reads per layer, 20 layers = 640 blocking reads per checkpoint, ~150 ms measured), but `_ring_natural` only indexes the shard of the chip that OWNS each block of
[p0, p1) (<= 4 blocks of 32 rows for a 128-row window). Lazy shards: read a chip's ring on first access, once. Same bytes (the same tensors, the same to_torch), 8x fewer reads."""
import numpy as np


class LazyShards:
    def __init__(self, tensors, to_host):
        self._t, self._to_host, self._cache = list(tensors), to_host, {}
        self.reads = 0

    def __len__(self):
        return len(self._t)

    def __getitem__(self, i):
        i = range(len(self._t))[i]
        if i not in self._cache:
            self._cache[i] = self._to_host(self._t[i])
            self.reads += 1
        return self._cache[i]

    def __iter__(self):
        for i in range(len(self._t)):
            yield self[i]


DISABLED = [False]  # set by the serve loop when a verification mismatch is seen: eager for the rest of the run
FORCE_EAGER = [False]  # verification: compute the same ring with the original eager reads


def install(live=None):
    """Patch tt.attention.WindowRing.host_rows (idempotent). live: optional callable -> bool, checked per call (False: the original eager list). Returns the original."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import attention as A

    cls = A.WindowRing
    if getattr(cls, "_ckpt_fast", False):
        return cls._orig_host_rows
    orig = cls.host_rows

    def host_rows(self):
        if DISABLED[0] or FORCE_EAGER[0] or (live is not None and not live()):
            return orig(self)
        return LazyShards(ttnn.get_device_tensors(self.t), lambda t: ttnn.to_torch(t).reshape(A.RING, self.width))

    cls.host_rows = host_rows
    cls._ckpt_fast = True
    cls._orig_host_rows = orig
    return orig
