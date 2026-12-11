"""Host layout of one micro-batch of taps for the H2D stream service. Pure numpy.

Received taps are tap-major ``[N, T, C, H]``. Device ``(r, d)`` of a ``dp x tp`` mesh trains on sequences
``[r N/dp, (r+1) N/dp)`` and holds columns ``[d h, (d+1) h)`` of every tap (``h = H / tp``): a strided slice. The
service's mapper splits strided slices on one host thread (~1.5 GB/s), so the receiver first scatters the micro-batch
into ``[dp, tp * (N/dp) * T * C, h]``, where every device's share is one contiguous chunk, with a few threads
(~35 GB/s), and the service then only cuts contiguous chunks. Each device gets ``[1, (N/dp) * T * C, h]`` and views
it as ``[N/dp, T, C, h]``. With the transport's "device" layout the senders cut each tap into its TP segments
(``to_segments``) and the receiver lands them in this layout directly, so the scatter is not needed."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def to_segments(tap: np.ndarray, out: np.ndarray, pool: ThreadPoolExecutor | None = None) -> np.ndarray:
    """One tap ``[C, H]`` as its ``tp`` TP column segments ``[tp, C, H / tp]`` (``out``, the same size), the order the
    "device" wire layout sends. With ``pool``, one segment per task."""
    c, hid = tap.shape
    if out.ndim != 3 or out.shape[1] != c or out.shape[0] * out.shape[2] != hid:
        raise ValueError(f"out is {out.shape}, expected [tp, {c}, {hid} / tp]")
    tp, h = out.shape[0], out.shape[2]

    def seg(d):
        np.copyto(out[d], tap[:, d * h : (d + 1) * h])

    list(pool.map(seg, range(tp))) if pool is not None else [seg(d) for d in range(tp)]
    return out


def tap_owners(tap_layers, layer_split) -> list:
    """The prefill rank that sends each tap. Tap ``L`` is layer ``L + 1``'s pre-attention input, so it belongs to the
    rank holding layer ``L + 1``; ``layer_split`` is the layers per rank in order (e.g. 24,24,24,21)."""
    bounds = np.cumsum(layer_split)
    owners = []
    for layer in tap_layers:
        r = int(np.searchsorted(bounds, layer + 1, side="right"))
        if r >= len(layer_split):
            raise ValueError(f"tap {layer}: layer {layer + 1} is past the split {list(layer_split)}")
        owners.append(r)
    return owners


def sharded_shape(n: int, taps: int, context: int, hidden: int, dp: int, tp: int) -> tuple:
    """Global shape of the per-device-contiguous layout."""
    if n % dp or hidden % tp:
        raise ValueError(f"{n} sequences / {hidden} columns do not split over dp {dp} x tp {tp}")
    return (dp, tp * (n // dp) * taps * context, hidden // tp)


class ShardScatter:
    """Copies ``[N, T, C, H]`` taps into the per-device-contiguous layout, one (replica, TP device) piece per task."""

    def __init__(self, dp: int, tp: int, threads: int = 8):
        self.dp, self.tp = dp, tp
        self.pool = ThreadPoolExecutor(threads)

    def __call__(self, taps: np.ndarray, out: np.ndarray) -> np.ndarray:
        n, t, c, hid = taps.shape
        if out.shape != sharded_shape(n, t, c, hid, self.dp, self.tp) or out.dtype != taps.dtype:
            raise ValueError(
                f"out is {out.shape} {out.dtype}, expected {sharded_shape(n, t, c, hid, self.dp, self.tp)}"
            )
        per, h = n // self.dp, hid // self.tp
        view = out.reshape(self.dp, self.tp, per, t, c, h)

        def piece(rd):
            r, d = rd
            np.copyto(view[r, d], taps[r * per : (r + 1) * per, :, :, d * h : (d + 1) * h])

        list(self.pool.map(piece, [(r, d) for r in range(self.dp) for d in range(self.tp)]))
        return out
