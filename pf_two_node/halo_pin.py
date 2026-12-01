"""Halo at m from P's own window 'pin' (pfrate 12-01, option (d) of state/pfrate_to_pf2X_accuracy.md).

Every window cache under WINDOW_KV_KEEP=snapshot128 has a ``pin`` (a WindowRing of 192 rows) that every window write fills with the positions [pin_at - 128, pin_at)
(``TtWindowCache._pin_put``; pin_at is max_seq - chunk by default: the pulled-back last chunk's carry). Setting pin_at = m before a no-tail request's chunks makes
the NORMAL plan (no split, no grid change) leave the window rows [m - 128, m) of every layer in the pin: the halo at m of exactly the computation P keeps as its
resident state. ``arm`` sets it, ``take`` reads it (host) and restores pin_at. The exact tail always covers [m - 128, m) (n - m < 512 < 2,688 rows), so the decoder
layers' rows are written too."""
import torch

WINDOW = 128


def arm(caches, m):
    """caches: the slot's window caches (runtime.state(kv, slot).window); -> the saved pin_at values (None where a cache has no pin) or None if any cache lacks one"""
    saved = []
    for c in caches:
        if getattr(c, "pin", None) is None:
            return None
        saved.append(c.pin_at)
    for c in caches:
        c.pin_at = int(m)
    return saved


def pin_natural(pin, p0, p1, width=512, ring_rows=None):
    """host: positions [p0, p1) held by a WindowRing (each block from its owner's chip copy) -> (rows bf16 [p1 - p0, width], covered bool [p1 - p0])"""
    ring_rows = ring_rows or pin.BLOCKS * 32
    out = torch.zeros(max(0, p1 - p0), width, dtype=torch.bfloat16)
    cov = torch.zeros(max(0, p1 - p0), dtype=torch.bool)
    shards = pin.host_rows()
    for j in range(pin.BLOCKS):
        q = pin.pos[j]
        if q is None:
            continue
        lo, hi = max(q, p0), min(pin.vend[j], p1)
        if lo < hi:
            src = shards[pin.own[j] or 0]
            out[lo - p0 : hi - p0] = src[q % ring_rows + lo - q : q % ring_rows + hi - q]
            cov[lo - p0 : hi - p0] = True
    return out, cov


def take(caches, m, saved):
    """-> {layer: ring-format bf16 [128, 512] (slot p % 128 = position p, as ring_host(m))} or None if a layer's pin does not hold all of [m - 128, m); restores pin_at
    and clears the pins (their contents are not the pulled-back carry the default pin_at expects)"""
    out = {}
    ok = True
    p0 = max(0, int(m) - WINDOW)
    for L, c in enumerate(caches):
        rows, cov = pin_natural(c.pin, p0, int(m))
        if not bool(cov.all()):
            ok = False
        ring = torch.zeros(WINDOW, rows.shape[1], dtype=torch.bfloat16)
        ring[torch.arange(p0, int(m)) % WINDOW] = rows
        out[L] = ring
    for c, s in zip(caches, saved):
        c.pin_at = s
        c.pin.reset()
    return out if ok else None
