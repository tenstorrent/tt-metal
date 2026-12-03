# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone APC (relpf/pone/PLAN.md Ph2, track "apc"): P's window carry as the APC's halo source, and the halo TAP.

A halo record of the prefix cache is the 128 window rows [s - 128, s) of every layer at a 512-block end s. P's carry gives them at a chunk
END (``TtWindowCache.carry(end)`` after the chunk). The prompt's TIP (the last multiple of 512 <= n, where the next turn of a conversation
resumes) usually lies INSIDE the last chunk: the tap takes it there, with no extra chunk, through the window cache's own pin
(WINDOW_KV_KEEP=snapshot128, P.42: a second ring that every write path fills with the rows of positions [pin_at - 128, pin_at), and that
``carry(pin_at)`` reads when the ring no longer holds them). ``arm`` points the pins at the tap position before the chunk, ``rows`` reads
the carry there after it, ``disarm`` restores the pins (their pulled-back position, rows reset).

``PWindowHalos`` is the halo part of a store / P backend for tt/p_apc.ApcBackend (``halo_rows`` / ``free_rows`` / ``tap_arm`` /
``tap_disarm``) over one P slot's window caches. No device work at import; no edit of attention.py (hot spot).
"""

from __future__ import annotations


def armable(windows) -> bool:
    """every window cache keeps a pin (WINDOW_KV_KEEP=snapshot128 with max_seq > chunk) and a ring"""
    return bool(windows) and all(
        getattr(w, "pin", None) is not None and getattr(w, "ring", None) is not None for w in windows
    )


def arm(windows, at: int) -> bool:
    """point every pin at ``at`` (rows reset) for the next chunk; -> False (nothing changed) when a cache keeps no pin"""
    if not armable(windows):
        return False
    for w in windows:
        w._tap_pin_at = w.pin_at
        w.pin_at = int(at)
        w.pin.reset()
    return True


def disarm(windows) -> None:
    """the pins back at their own position (rows reset: the pulled-back carry is re-taken by the next write that covers it)"""
    for w in windows:
        if hasattr(w, "_tap_pin_at"):
            w.pin_at = w._tap_pin_at
            del w._tap_pin_at
            w.pin.reset()


def rows(windows_by_layer: dict, at: int, layers) -> dict:
    """{layer: [1, 1, 128, 512] bf16 ROW_MAJOR on every chip} = the carry [at - 128, at) of each layer (after the chunk that ends at /
    contains ``at``); free them with ``free``"""
    return {int(L): windows_by_layer[int(L)].carry(int(at)) for L in layers}


def free(windows_by_layer: dict, got: dict) -> None:
    """free the carries of ``rows`` unless one is a cache's own tensor (the shared zero carry, or a full-range slice of a kept tail:
    pf_two_node/p7_inproc._free_carry's rule)"""
    import ttnn

    for L, t in got.items():
        if t is None or not t.is_allocated():
            continue
        w = windows_by_layer.get(int(L))
        own = [getattr(getattr(w, "tables", None), "zero_carry", None)]
        tail = getattr(w, "_tail", None)
        if tail is not None:
            own.append(tail[1])
        if any(x is not None and x.is_allocated() and x.buffer_address() == t.buffer_address() for x in own):
            continue
        ttnn.deallocate(t)


class PWindowHalos:
    """The APC's halo hooks over P's window caches of the slot a user's request runs in. ``windows_of(user)`` -> {layer: TtWindowCache}
    (e.g. ``lambda u: dict(enumerate(runtime.state(kv, slot).window))``)."""

    def __init__(self, windows_of):
        self.windows_of = windows_of

    def halo_rows(self, user, at, layers):
        return rows(self.windows_of(user), at, layers)

    def free_rows(self, user, got):
        free(self.windows_of(user), got)

    def tap_arm(self, user, at):
        return arm(list(self.windows_of(user).values()), at)

    def tap_disarm(self, user):
        disarm(list(self.windows_of(user).values()))
