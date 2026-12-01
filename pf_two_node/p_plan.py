"""Chunk plans of a P request (pure: CPU-testable; the model's ``last_start`` is passed in).

pfrate 11-30 (pf_zc5 crash, .45 22:16Z): a RESUME of a resident prefix at base 433,152 with a 2,914-token delta, split at the halo point m = 435,712 (P_ZC_HALO_M), planned its
exact last chunk [433152, 435712) although the model's last_start(435712) = 433,024 < base: the model raised (DECODER_SKIP=exact) and the uncaught error ended the P process.
Rules here: the last chunk never starts after ``last_start`` unless it continues the slot's resident state with the decoder on (P's 'cont', device-validated): that
needs the chunk to start AT the resident cap (decoder rings valid there), so it is allowed for kinds cont / resume (base = the entry's cap) and the [m, n) chunk of a split,
never for a ring checkpoint (layers 0-19 only)."""


def chunks_to(end, base, chunk, last_start, tailfit=True):
    """[(lo, hi, last)] from ``base`` to ``end``: grid chunks below the exact last chunk start ls = last_start(end), then [ls, end). tailfit: move ls DOWN to the chunk grid
    when the longer tail still fits one chunk (never up). ls < base (a resident prefix already past the exact-tail start) -> one chunk [base, end) that needs the cont bypass."""
    ls = int(last_start(end))
    if tailfit and end > chunk:
        ls2 = (base + max(0, (ls - base) // chunk * chunk)) // 32 * 32
        if base <= ls2 <= ls and end - ls2 <= chunk:
            ls = ls2
    import os as _os

    al = int(_os.environ.get("P_PLAN_ALIGN", "0") or 0)  # (pfrate 12-01 accuracy A/B: the exact last chunk starts on a multiple of al (D-local's 512 prefill grid); only moves ls DOWN, the tail must still fit one chunk)
    if al > 0 and ls >= base:
        ls3 = ls // al * al
        if base <= ls3 <= ls and end - ls3 <= chunk:
            ls = ls3
    if ls < base:
        return [(base, end, True)]
    return [(lo, min(lo + chunk, ls), False) for lo in range(base, ls, chunk)] + [(ls, end, True)]


def plan_request(n, base, kind, chunk, last_start, end=None, halo=False, tailfit=True, max_seq=None):
    """-> (chunks, halo_m, bypass) for a request of n tokens computed from ``base`` (store kind ``kind``). ``end``: the compute end (n in no-tail mode; the tail-mode cap otherwise).
    ``halo``: P_ZC_HALO_M active for this request (no-tail, D supports it): compute to m = floor512(n) first, then ONE cont chunk [m, n). ``bypass``: chunk starts whose
    last-start check the model must skip (cont semantics). Raises ValueError for a plan the model would refuse (the serve loop aborts that one request)."""
    end = n if end is None else int(end)
    halo_m, bypass = 0, set()
    if kind == "same":
        return [], 0, bypass
    if kind == "cont":
        chunks = [(base, end, True)]
        bypass.add(base)
    else:
        chunks = chunks_to(end, base, chunk, last_start, tailfit)
    m = n // 512 * 512
    if halo and n % 512 and m >= 512 and base < m and end == n and (max_seq is None or m + chunk <= max_seq):  # (the [m, n) chunk runs padded to ``chunk`` rows: near max_seq no split)
        if kind == "cont" or (kind == "resume" and base > last_start(m)):
            if m - base <= chunk:  # (continue from the resident cap with the decoder on: [base, m) then [m, n))
                chunks, halo_m = [(base, m, True), (m, n, True)], m
                bypass |= {base, m}
        elif kind in ("cold", "resume", "ckpt") and base <= last_start(m):
            chunks, halo_m = chunks_to(m, base, chunk, last_start, tailfit) + [(m, n, True)], m
            bypass.add(m)
        # (a ring checkpoint above last_start(m): no split for this request; D imports at an earlier turn's m)
    for lo, hi, last in chunks:
        if last and lo > last_start(hi) and lo not in bypass:
            raise ValueError(f"plan: last chunk [{lo}, {hi}) starts after last_start {last_start(hi)} (kind {kind}, base {base})")
        if hi - lo > chunk:
            raise ValueError(f"plan: chunk [{lo}, {hi}) longer than {chunk}")
        if max_seq is not None and lo + chunk > max_seq:
            raise ValueError(f"plan: chunk [{lo}, {hi}) padded to {chunk} rows overruns max_seq {max_seq}")
    for lo in bypass:
        if lo not in (base, m) or (lo == base and kind not in ("cont", "resume")):
            raise ValueError(f"plan: cont bypass at {lo} needs the resident cap (kind {kind}, base {base})")
    return chunks, halo_m, bypass


def ship_from(d_hit, cap, page_tokens=128, align=512):
    """P_ZC delta start: D's hit, clamped to the state, rounded DOWN to whole pages and to ``align`` tokens (pfkx 12-01 piece 2a: a delta's KEYCOL then starts
    on a whole bfp8 tile row of D's decode slab, 512 tokens = 256 entries at ratio 2 / 512 at ratio 1 = 32 slab rows of 8 columns). Re-ships < align tokens."""
    pt = int(page_tokens)
    al = max(pt, int(align)) // pt * pt or pt
    return min(int(d_hit), int(cap)) // al * al
