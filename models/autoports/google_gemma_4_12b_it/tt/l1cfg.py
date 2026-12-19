"""Worker L1 size of every device this model opens (decode tests, sweep, generator tests, serve.sh).

Shrinking worker L1 by CFG_RING_EXTRA bytes moves the L1 allocator base up by that much and enlarges the per-core
kernel-config ring (the region below the base) by the same amount. With the ring large enough for the sliding and
the full layer programs' binaries at once, the trace keeps both resident and the 16 sliding <-> full program
switches per decode step stop re-sending every binary after the previous layer ends (44-70 us each, ~0.97 ms per
step at 69 KB). The M engine's weight ring (DecodeLayerM.set_l1_floor) gives up the same bytes.

One value for every opener: CFG_RING_EXTRA below, GEMMA4_CFG_RING_EXTRA=<bytes> overrides it. No ttnn import at
module level: scripts/serve.sh reads worker_l1_size() with runpy.
"""

import os

# p150 default worker L1 (ttnn's DEFAULT_WORKER_L1_SIZE = 0 means "hardware default"; L1 view at 2026-12-18 22:30Z)
WORKER_L1_DEFAULT = 1460288
L1_ALLOC_BASE_DEFAULT = 1572864 - WORKER_L1_DEFAULT  # 112576: L1 allocator base at the default worker L1
CFG_RING_EXTRA = 73728  # bytes taken from worker L1 for the kernel-config ring: both layer kinds' binaries stay
# resident (sliding<->full switch 70/44 us -> ~1.5 us; -0.78 ms/step at every decode point; P1, 5a6b00a6f34 window)


def cfg_ring_extra():
    v = int(os.environ.get("GEMMA4_CFG_RING_EXTRA", str(CFG_RING_EXTRA)))
    assert v >= 0 and v % 4096 == 0, v
    return v


def worker_l1_size():
    """Worker L1 size to open the device with, or 0 for ttnn's default (no extra ring)."""
    extra = cfg_ring_extra()
    return WORKER_L1_DEFAULT - extra if extra else 0


def device_kwargs(**kw):
    """open_device / open_mesh_device keywords: `kw` plus worker_l1_size when the ring is enlarged (that binding takes
    worker_l1_size only with l1_small_size and dispatch_core_config given too)."""
    wl1 = worker_l1_size()
    if wl1:
        import ttnn

        kw.setdefault("l1_small_size", int(ttnn._ttnn.device.DEFAULT_L1_SMALL_SIZE))
        kw.setdefault("dispatch_core_config", ttnn.device.DispatchCoreConfig())
        kw["worker_l1_size"] = wl1
    return kw


if __name__ == "__main__":
    print(worker_l1_size())
