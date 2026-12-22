# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone Ph3 (relpf/pone/PLAN.md, track "tail"): P computes everything rel7's prefill produced for decode, so rel7's prefill can go.

Beyond the store's state (pool latents, key slabs, rings: tt/p_store.py), rel7's prefill produced for decode:
  * layers 21-39 on the last R tokens of the prompt (tt/replay_cfg.py: they only read layer 20's KV, so only the tail matters);
  * the drafter taps: the mean of the 4 mHC streams at the inputs of layers 37 / 38 / 39 over [n - 128, n) (tt/prefill_taps.py layout), tap_n == n;
  * the first token: rel7's head on the last hidden row, device greedy (``sample_global``) or host logits for sampled / structured rows;
  * prev_cs of the ratio-2 sources 2 / 8 / 14: the [kv | score] projection row of the prompt's last token (decode pools it with position n).

Here:
  Rel7Weights    P's weight provider (P tt/weight_source.py): the layers' attention shards wq_b / wo_a / wo_b from rel7's decode attention
                 (identical TP column shards, audit_share F4; wo_a carries 512 zero rows first = ``lead``), the routed experts' ring tensors
                 (D5: one shared copy; consumer = share track) and (TODO) the RoPE tables. ``standalone`` builds the dense shards from checkpoint
                 tensors with rel7's own transform (``dense_host``) for tests that have no rel7 model.
  zone_plan      P's chunk grid of a request with DECODER_SKIP=exact's flags: last=False outside the zone (layers 0-19 + layer 20's KV head),
                 None inside it (every layer: 20-39 run, their windows truncated at the zone's first chunk). R = PONE_TAIL_R (default 3072:
                 D4, user 12-03); exact when the zone's first chunk starts at or before n - 2668 (P's exact_rows: 20 decoder layers x 127 + 128).
  PTail          P's tail sink (P tt/tail_api.py): ``bind`` a request; P's model calls ``layer_in`` (taps) and ``proj_rows`` (prev_cs) on the
                 chunks; ``finish(last_out)`` after the last chunk writes the taps into rel7's stash (m.sink.taps, tap_n), runs rel7's head on
                 P's row n - 1 (-> (token, logits row | None), rel7's prefill result format) and updates prev_cs on the user's row.

Allocation rule (TRACKS.md): every persistent buffer (tap rows, prev_cs rows, select ids, zero rows) is made in ``PTail.__init__``, before
rel7's first trace capture; per-call temporaries are freed before the call returns. Collectives go through ``self.cc`` (P's ccl: the TP sum
and the gathers, data moves and exact adds of zeros) so the CPU test can drive the sink on a fake mesh.
"""

from __future__ import annotations

import os
import time

import torch

SKIP = 0xFFFFFFFF
TAP_LAYERS = (37, 38, 39)
TAP_ROWS = 128
ROW_W = 512  # the taps stash row width (tt/prefill_taps.py)
PREV_CS_LAYERS = (2, 8, 14)
HEAD_DIM = 512
DEFAULT_R = 3072


# ------------------------------------------------------------------------------------------------------------------------------------ zone
def zone_rows() -> int:
    """R: the prompt's last R tokens run layers 21-39 (PONE_TAIL_R, default 3072: D4, user 12-03; layer 20 KV-only outside the zone)."""
    return int(os.environ.get("PONE_TAIL_R", str(DEFAULT_R)))


def stair_mode() -> str:
    """PONE_TAIL_STAIR (T-stair, default off): ``off``: the uniform zone on P's grid from the request start. ``split``: step 0, a zone
    that would span two chunks is one chunk (zone_plan). ``stair`` (1 / on): the per-layer staircase pass, not built yet (refused).
    """
    v = os.environ.get("PONE_TAIL_STAIR", "off").strip().lower()
    if v in ("", "0", "off", "false"):
        return "off"
    if v == "split":
        return "split"
    if v in ("1", "on", "stair", "true"):
        return "stair"
    raise ValueError(f"PONE_TAIL_STAIR={v!r}: off | split | stair")


def resume_b_on() -> bool:
    """PONE_TAIL_RESUME_B=1 (apc's resume contract row 6, default off): a request resumed at h whose decoder carry (part B: the window
    rows [h - 128, h) of layers 20-39, restored into rel7's rings by the APC through the store's put_carry and read by P as its carry,
    store ST-3) may start its zone at h: zone_plan(.., carry_from=h)."""
    return os.environ.get("PONE_TAIL_RESUME_B", "0") == "1"


def zone_plan(
    n: int,
    chunk: int,
    R: int | None = None,
    start: int = 0,
    exact_rows: int = 2668,
    split: bool | None = None,
    carry_from: int | None = None,
) -> list[tuple[int, int, bool | None]]:
    """Chunks [(lo, hi, last)] covering [start, n) on P's grid from ``start``; ``last`` is begin_chunk's flag under DECODER_SKIP=exact:
    False = not in the zone (the decoder skipped), None = in the zone (every layer runs; no last-chunk start check). The zone = the chunks
    holding any of [n - R, n). Raises ValueError when the zone's first chunk would start after n - exact_rows on a request that has rows
    before it (the decoder's windows would be inexact at n - 128; a zone starting at position 0 has no skipped rows).
    ``split`` (None: PONE_TAIL_STAIR=split; T-stair step 0): when the zone would hold two chunks (the last chunk shorter than R: ~60 % of
    long prompts at R 3072 / chunk 5120), the second-to-last chunk ends at cut = floor512(n - R) and the zone is the one chunk [cut, n)
    (n - cut <= R + 511 <= chunk). The chunk count is unchanged, every chunk end but n stays on the 512 grid (the APC's records), and the
    decoder windows are exact at n and at the tip (cut <= n - R). The cut chunk is a partial, non-zone chunk (P pads it, as a last one).
    ``carry_from`` (PONE_TAIL_RESUME_B=1, apc's resume contract row 6): the request resumes at ``start`` = carry_from with the decoder
    layers' window carry [start - 128, start) restored (part B): a zone that starts at the request's start is then exact from there (every
    decoder window complete), so the Ph2 refusal below does not apply. Ignored with the switch off; a carry anywhere but the request's
    start is refused (the carry is restored at the resume point only).
    """
    n, chunk, start = int(n), int(chunk), int(start)
    R = zone_rows() if R is None else int(R)
    assert 0 <= start < n and chunk > 0 and start % 32 == 0, (start, n, chunk)
    restored = carry_from is not None and resume_b_on()
    if restored and int(carry_from) != start:
        raise ValueError(f"zone_plan: the decoder carry is restored at {carry_from}, the request starts at {start}")
    if split is None:
        mode = stair_mode()
        if mode == "stair":
            raise NotImplementedError(
                "PONE_TAIL_STAIR=stair: the per-layer staircase pass is not built (T-stair step 1); use split or off"
            )
        split = mode == "split"
    z = max(start, n - R)
    out = [(lo, min(lo + chunk, n), None if min(lo + chunk, n) > z else False) for lo in range(start, n, chunk)]
    zi = [i for i, (_, _, last) in enumerate(out) if last is None]
    if split and len(zi) == 2:
        a = out[zi[0]][0]
        cut = max(a, z // 512 * 512)
        if n - cut <= chunk:
            out = out[: zi[0]] + ([(a, cut, False)] if cut > a else []) + [(cut, n, None)]
    first = next(lo for lo, _, last in out if last is None)
    if first > 0 and first > n - exact_rows and not (restored and first == start):
        if first == start:  # TODO(Ph2): a resume at h with n - h < R needs the decoder layers' carry from the APC halos
            raise ValueError(
                f"tail zone starts at the request's start {start} with n {n} - start < {exact_rows}: the decoder layers' window "
                "carry before it is not restored (TODO(Ph2): HaloStore halos of layers 20-39)"
            )
        raise ValueError(
            f"tail zone first chunk {first} > n - exact_rows = {n - exact_rows} (R {R} too small for chunk {chunk})"
        )
    return out


def zone_flag(
    lo: int,
    hi: int,
    total: int,
    R: int | None = None,
    start: int = 0,
    carry_from: int | None = None,
    exact_rows: int = 2668,
) -> bool | None:
    """begin_chunk's ``last`` for the chunk [lo, hi) of a request [start, total) whose chunks someone else cut (the server: the plugin's
    step pieces -> pone_driver.plan_chunks): zone_plan's rule for any chunking. None = a zone chunk (hi > z = max(start, total - R): every
    layer), False = layers 0-19 + layer 20's KV head. The zone's first chunk (lo <= z < hi) must start at 0, at or before total - exact_rows,
    or (PONE_TAIL_RESUME_B=1 with the decoder carry restored at the request's start: ``carry_from`` == start, apc's contract row 6) at the
    request's start; else ValueError (its decoder windows would be inexact at total - 128). Replaces pone_wire.zone_flag (one source).
    """
    lo, hi, total, start = int(lo), int(hi), int(total), int(start)
    R = zone_rows() if R is None else int(R)
    assert start <= lo < hi <= total, (start, lo, hi, total)
    restored = carry_from is not None and resume_b_on()
    if restored and int(carry_from) != start:
        raise ValueError(f"zone_flag: the decoder carry is restored at {carry_from}, the request starts at {start}")
    z = max(start, total - R)
    if hi <= z:
        return False
    if lo <= z and lo > 0 and lo > total - exact_rows and not (restored and lo == start):
        if lo == start:
            raise ValueError(
                f"tail zone starts at the request's start {start} with n {total} - start < {exact_rows}: the decoder layers' window "
                "carry before it is not restored (TODO(Ph2): pass carry_from with PONE_TAIL_RESUME_B=1 when part B was restored)"
            )
        raise ValueError(
            f"tail zone first chunk {lo} > n - exact_rows = {total - exact_rows} (R {R} too small for its chunk)"
        )
    return None


def align_gain(
    pos: int, total: int, chunk: int, R: int | None = None, split: bool = False, start: int = 0
) -> tuple[int, int]:
    """``(replays, extra)`` of ending the piece at ``pos`` (off the chunk grid, total - pos > chunk) at b = ceil(pos / chunk) * chunk instead
    of pos + chunk, every later piece taking one chunk: ``replays`` full chunk-aligned non-final pieces the aligned plan gains (the plan from
    pos has none), ``extra`` pieces it adds (0 or 1). With b - pos = r, total - b = q * chunk + s: one more piece when 0 < s <= chunk - r;
    the final piece never replays (s == 0: the last full chunk is final); with ``split`` the zone cut of the piece at b + (q - 1) * chunk
    (``piece_end``) makes that chunk partial when the cut lies inside it. The chunk at b does not replay either (§14.2): [pos, b) is
    partial, so it keeps no window tail and the chunk at b reads its carry from the ring, which P does not capture
    (runners/adapter._ring_carry_blocked); a replay needs a whole chunk before it."""
    pos, total, chunk = int(pos), int(total), int(chunk)
    R = zone_rows() if R is None else int(R)
    b = -(-pos // chunk) * chunk
    q, s = divmod(total - b, chunk)
    extra = int(0 < s <= chunk - (b - pos))
    if s == 0:
        full = q - 1
    else:
        cut = max(int(start), max(int(start), total - R) // 512 * 512)
        eats = split and q >= 1 and b + (q - 1) * chunk < cut < total - s and total - cut <= chunk
        full = q - int(eats)
    return max(0, full - 1), extra


def align_end(
    pos: int, end: int, total: int, chunk: int, R: int | None = None, split: bool = False, start: int = 0
) -> int:
    """perf-trace §14 (PONE_RESUME_ALIGN): a piece that starts OFF the chunk grid (an APC resume at h, h mod chunk != 0; the server's hits
    land on the 512 grid) ends at the next chunk boundary b = ceil(pos / chunk) * chunk when b lies inside it, the rest of the request does
    not fit one chunk, and the aligned plan gains more replayed chunks than the pieces it adds (``align_gain``: replays > extra), so every
    later piece starts on the grid (P replays chunk-aligned starts only; off the grid every later chunk ran eager [M wire pb8]). No hit
    token is lost. Otherwise ``end``. (Without the gain test short suffixes lose time [C cost model: eager 95 ms, replay 13 ms per
    chunk]: the added piece and the chunk at b are eager.)"""
    pos, end, total, chunk = int(pos), int(end), int(total), int(chunk)
    if pos % chunk == 0 or total - pos <= chunk:
        return end
    b = -(-pos // chunk) * chunk
    if not pos < b < end:
        return end
    replays, extra = align_gain(pos, total, chunk, R, split, start)
    return b if replays > extra else end


def resume_align_on() -> bool:
    """PONE_RESUME_ALIGN=1 (default off; perf-trace §14): piece plans align an off-grid start to the chunk grid (``align_end``)"""
    return os.environ.get("PONE_RESUME_ALIGN", "0").strip() == "1"


def piece_end(
    pos: int,
    budget_end: int,
    total: int,
    chunk: int,
    R: int | None = None,
    start: int = 0,
    split: bool | None = None,
    align: bool | None = None,
) -> int:
    """Where a prefill step's piece that starts at ``pos`` must end, given the scheduler's own end ``budget_end`` (pos + its token budget,
    capped at total): T-stair step 0 (PONE_TAIL_STAIR=split) on a grid someone else cuts. When the rest of the request [pos, total) does
    not fit one P chunk and the zone [z, total) would (z = max(start, total - R)), the piece ends at cut = floor512(z) if that lies inside it,
    so the next piece [cut, total) is the one zone chunk (as zone_plan(split=True)); otherwise ``budget_end``. Every end stays on the
    512 grid (the APC's records). split None: PONE_TAIL_STAIR. ``align`` (None: PONE_RESUME_ALIGN; perf-trace §14): when no zone cut
    applies, a piece that starts off the chunk grid ends at the next chunk boundary when that gains replays (``align_end``); the zone
    cut keeps priority."""
    pos, budget_end, total, chunk = int(pos), int(budget_end), int(total), int(chunk)
    R = zone_rows() if R is None else int(R)
    if split is None:
        split = stair_mode() == "split"
    if align is None:
        align = resume_align_on()
    if split and total - pos > chunk:
        z = max(int(start), total - R)
        cut = max(int(start), z // 512 * 512)
        if pos < cut < budget_end and total - cut <= chunk:
            return cut
    return align_end(pos, budget_end, total, chunk, R, split, start) if align else budget_end


# ------------------------------------------------------------------------------------------------------------------- exactness (CPU)
WIN = 128  # attention window (positions p - 127 .. p)
STAIR = (
    (tuple(range(20, 25)), 3072),
    (tuple(range(25, 33)), 2048),
    (tuple(range(33, 40)), 1024),
)  # T-stair (coordinator 12-03)


def layer_starts(
    n: int, chunk: int = 5120, mode: str = "uniform", R: int | None = None, start: int = 0, steps=STAIR
) -> dict:
    """{layer: first position it runs on} for layers 20..39. uniform: zone_plan's first zone chunk for every decoder layer; stair: step k's
    layers on the last rows_k positions (start 32-aligned down, clamped at the request start)."""
    if mode == "uniform":
        z = next(lo for lo, _, last in zone_plan(n, chunk, R=R, start=start) if last is None)
        return {L: z for L in range(20, 40)}
    out = {}
    for layers, rows in steps:
        s0 = max(int(start), (n - rows) // 32 * 32)
        for L in layers:
            out[L] = s0
    return out


def exact_from(n: int, starts: dict, l20_window: bool = False, win: int = WIN, carry_at: int | None = None) -> dict:
    """Per layer 19..39 the first position from which its OUTPUT is exact, given where each decoder layer runs (``starts``) with its window
    truncated there (start class 0: rows before it masked) unless the layer's carry is complete (layer 20 with ``l20_window``, or a start at
    position 0). Layer 19's output is exact everywhere (layers 0-19 run on every chunk). Output p of layer L is exact iff p >= s_L (computed),
    its 128 window rows are all present (p - 127 >= s_L, or the carry is complete) and its input is exact on [p - 127, p].
    ``carry_at`` (a request resumed there, apc's resume contract row 6): the request has no rows before it, every layer's carry
    [carry_at - 128, carry_at) is restored (exact), so layer 19's output is exact from carry_at and a decoder layer starting at carry_at
    has a complete window there.
    """
    base = 0 if carry_at is None else int(carry_at)
    e = {19: base}
    for L in range(20, 40):
        s = int(starts[L])
        full_carry = s == 0 or (L == 20 and l20_window) or (carry_at is not None and s == base)
        own = s if full_carry else s + (win - 1)
        prev = e[L - 1]
        e[L] = max(own, prev + (win - 1) if prev > base else base)
    return e


def tail_exact(n: int, starts: dict, l20_window: bool = False, keep: int = WIN, carry_at: int | None = None) -> dict:
    """What decode / the drafter read, exact? window rows of layers 21-39 at [n - keep, n) (= each layer's input there), taps (inputs of
    37 / 38 / 39) at [n - 128, n), layer 39's output on the last 128 rows (row n - 1: the first token). -> dict of bools + the bounds.
    """
    e = exact_from(n, starts, l20_window, carry_at=carry_at)
    lo = max(
        0, n - keep, 0 if carry_at is None else int(carry_at)
    )  # (a resume: rows before carry_at are the restored carry)
    win_ok = all(e[L - 1] <= lo and starts[L] <= lo for L in range(21, 40))
    tlo = max(0, n - TAP_ROWS, 0 if carry_at is None else int(carry_at))
    taps_ok = all(e[L - 1] <= tlo and starts[L] <= tlo for L in TAP_LAYERS)
    out_ok = e[39] <= max(0, n - WIN, 0 if carry_at is None else int(carry_at))
    rows = sum(n - starts[L] for L in range(20, 40))
    return dict(window_rows=win_ok, taps=taps_ok, last128=out_ok, first_token=e[39] <= n - 1, rows=rows, e=e)


def tip_of(n: int, block: int = 512) -> int:
    """The APC tip: the last multiple of ``block`` <= n (the next turn's resume point)."""
    return int(n) // block * block


def halo_exact(n: int, starts: dict, at: int, l20_window: bool = False, carry_at: int | None = None) -> bool:
    """APC part B (apc F-A13): the halo record at block end ``at`` = every decoder layer's window rows [at - 128, at): exact iff each layer
    20..39 ran there and its input is exact from at - 128."""
    if at <= 0:
        return True
    e = exact_from(n, starts, l20_window, carry_at=carry_at)
    lo = max(
        0, at - WIN, 0 if carry_at is None else int(carry_at)
    )  # (a resume: rows before carry_at are the restored carry)
    return all(starts[L] <= lo and e[L - 1] <= lo for L in range(20, 40))


def stair_search(
    n: int,
    tip: int | None = None,
    shapes=(1024, 2048, 3072, 5120),  # (P's legal, trace-compatible chunk shapes: coordinator 12-03)
    l20_window: bool = False,
    need_tip: bool = True,
):
    """T-stair design (CPU): the cheapest per-layer chunk shape X_L (L = 20..39, non-increasing up the stack: each step takes the last rows
    of the layer below; step start = n - X_L, 32-aligned down) such that everything decode / the drafter read is exact at n (tail_exact) and,
    with ``need_tip``, the APC tip's part-B halo is exact (halo_exact at tip_of(n)). -> (rows, {layer: shape}) or None.
    """
    import itertools

    tip = tip_of(n) if tip is None else int(tip)
    best = None
    S = sorted(shapes, reverse=True)
    # a non-increasing sequence of 20 shapes = how many layers take each shape (compositions of 20 into len(S) parts)
    for cut in itertools.combinations(range(20 + len(S) - 1), len(S) - 1):
        counts, prev = [], -1
        for c in cut + (20 + len(S) - 1,):
            counts.append(c - prev - 1)
            prev = c
        seq = [x for x, k in zip(S, counts) for _ in range(k)]
        rows = sum(seq)
        if best is not None and rows >= best[0]:
            continue
        starts = {L: max(0, (n - x) // 32 * 32) for L, x in zip(range(20, 40), seq)}
        r = tail_exact(n, starts, l20_window)
        if not (r["window_rows"] and r["taps"] and r["last128"]):
            continue
        if need_tip and not halo_exact(n, starts, tip, l20_window):
            continue
        best = (rows, dict(zip(range(20, 40), seq)))
    return best


# --------------------------------------------------------------------------------------------------------------------------- weights
def dense_host(
    wq_b: torch.Tensor, wo_a: torch.Tensor, wo_b: torch.Tensor, n_heads=64, head_dim=HEAD_DIM, groups=8, rank=1024
):
    """rel7's dense transform (tt/attention.py DSV41Attention.__init__): checkpoint wq_b [H 512, q_lora], wo_a [G rank, (H/G) 512],
    wo_b [dim, G rank] -> the whole host tensors rel7 uploads: wq_b^T [1, 1, q_lora, H 512] (column-sharded on dim 3), wo_a
    [1, 1, 512 + (H/G) 512, G rank] (512 zero rows first, column-sharded on dim 3: chip c = group c), wo_b^T [1, 1, G rank, dim]
    (sharded on dim 2)."""
    q_lora = wq_b.shape[-1]
    wq = wq_b.T.reshape(1, 1, q_lora, n_heads * head_dim)
    a = wo_a.reshape(groups, rank, n_heads * head_dim // groups).permute(2, 0, 1).reshape(-1, groups * rank)
    wa = torch.cat([torch.zeros(head_dim, a.shape[1]), a.float()]).reshape(1, 1, -1, groups * rank)
    wb = wo_b.T.reshape(1, 1, groups * rank, wo_b.shape[0])
    return wq, wa, wb


def chip_shards(full: torch.Tensor, dim: int, cols: int) -> list[torch.Tensor]:
    """A column-sharded host tensor's per-chip pieces (ShardTensor2dMesh dims (None, dim): chip column c takes chunk c)."""
    return list(full.chunk(cols, dim=dim))


class Rel7Weights:
    """P's weight provider (P tt/weight_source.py protocol) on rel7's resident tensors.

    ``m``: rel7's DSV41Model (dense from ``m.attns[L]``, experts from ``m.layers``' decode expert state), or ``standalone``:
    {layer: (wq_b, wo_a, wo_b) device tensors} for tests without a rel7 model (``upload_dense`` makes them with rel7's transform).
    """

    def __init__(self, m=None, standalone: dict | None = None):
        assert (m is None) != (standalone is None), "Rel7Weights: rel7's model or standalone tensors"
        self.m, self.standalone = m, standalone

    def dense(self, layer: int) -> dict:
        if self.standalone is not None:
            wq, wa, wb = self.standalone[int(layer)]
        else:
            a = self.m.attns[int(layer)]
            wq, wa, wb = a.wq_b, a.wo_a, a.wo_b
        return {"wq_b": wq, "wo_a": wa, "wo_b": wb, "lead": HEAD_DIM}

    def experts(self, layer: int) -> dict:
        """D5 (state/pone_share_to_tail.md): rel7's ring-40 expert tensors of the layer, read in place by share's consumer."""
        if self.m is None:
            raise NotImplementedError("Rel7Weights.experts: standalone mode has no rel7 experts")
        es = self._expert_state(int(layer))
        fmt = "d_mse" if os.environ.get("DSV41_MOE_QUANT") == "mse" else "bfp4"
        # (pone wire: the consumer's keys, state/pone_share_to_tail.md 03:40Z / 03:43Z: perm = P's router-row order under rel7's placement, ring 40)
        from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

        # (rf-pstep: DSV41_MOE_RC installed this layer's 12 + R slot tensors - moe_rc.install - their replica table row
        # [384] (decode expert -> replica chip or -1) and R; P routes into the replica slots with DSV41_RFP_P_RC=1)
        rc, rc_rep = 0, None
        if getattr(es, "rc_layer", None) is not None:
            from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

            rc, rc_rep = int(moe_rc.plan().R), moe_rc.plan().rep[int(layer)]
        return {
            "w0_w1": es.tt_w0_w1,
            "w2": es.tt_w2,
            "rc": rc,
            "rc_rep": rc_rep,
            "perm": moe_place.p_router_perm(int(layer)),
            "ring": int(os.environ.get("MOE_COMPUTE_RING", "40")),
            "layout": "ring40",
            "fmt": fmt,
            "layer": int(layer),
        }

    def _expert_state(self, layer: int):
        for L, lay, _ in getattr(self.m, "built", []):
            if L == layer:
                return lay.moe.decode.expert_state
        raise KeyError(f"rel7 model has no layer {layer}")

    def rope(self, kind: str) -> dict:
        """rel7's CompactRope tables of ``kind`` ("plain": the window-only layers; "yarn": the compressed layers, rel7's ratio-1 step
        group): {"cos", "sin"} [P, 64] bf16 ROW_MAJOR, replicated (DSV41_ROPE_SHARD=0 only; values = P's pair_table, audit_share §7).
        standalone: the tables given at construction (tests)."""
        if self.standalone is not None:
            return dict(self.standalone["rope"][kind])
        groups = self.m.step_groups
        g = groups[0] if kind == "plain" else groups.get(1, groups.get(2))
        r = getattr(g, "rope", None)
        assert (
            r is not None and not r.sharded
        ), "ROPE_SRC=rel7 needs rel7's compact rope tables, replicated (DSV41_ROPE_SHARD=0)"
        return {"cos": r.t["C"], "sin": r.t["S"]}


def upload_dense(mesh, wq, wa, wb, dtype=None):
    """The standalone dense shards: rel7's host tensors (``dense_host``) uploaded as rel7 does (bfloat8_b TILE DRAM interleaved; wq_b and
    wo_a column-sharded on dim 3, wo_b on dim 2)."""
    import ttnn

    dtype = dtype or ttnn.bfloat8_b
    rows, cols = tuple(mesh.shape)

    def up(t, dim):
        return ttnn.from_torch(
            t.contiguous(),
            device=mesh,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(None, dim), mesh_shape=(rows, cols)),
        )

    return up(wq, 3), up(wa, 3), up(wb, 2)


# ------------------------------------------------------------------------------------------------------------------------------ host ids
def own_block(chunk: int, sp: int, tp: int) -> int:
    """Rows a chip holds under P's OWN_ROWS: chip (r, c) = block q = r tp + c, positions [start + q B, start + (q + 1) B)."""
    assert chunk % (32 * sp * tp) == 0, (chunk, sp, tp)
    return chunk // (sp * tp)


def tap_select_ids(n: int, start: int, end: int, chunk: int, sp: int, tp: int) -> torch.Tensor | None:
    """Per chip the own-row index of every tap row j (position n - 128 + j) it holds in the chunk [start, end), else B (the zero row):
    int64 [sp, tp, 128]; None when the chunk holds no tap row."""
    B = own_block(chunk, sp, tp)
    pos = torch.arange(n - TAP_ROWS, n)
    ok = (pos >= max(start, 0)) & (pos < end)
    if not bool(ok.any()):
        return None
    loc = pos - start
    ids = torch.full((sp, tp, TAP_ROWS), B, dtype=torch.int64)
    for q in range(sp * tp):
        mine = ok & (loc >= q * B) & (loc < (q + 1) * B)
        ids[q // tp, q % tp] = torch.where(mine, loc - q * B, torch.full_like(loc, B))
    return ids


def tap_stash_ids(n: int, user: int, U: int, rows: int, d_model: int = 5120) -> torch.Tensor:
    """Stash row ids [rows, 128 x 10] of the tap rows j (position n - 128 + j) of decode user ``user`` (mesh row user // U, in-row ud =
    user % U), without the layer's base offset (tt/prefill_taps.py: row 10 (ud 128 + p % 128) + c); SKIP for positions < 0 and on every
    other mesh row."""
    pieces = d_model // ROW_W
    r, ud = int(user) // int(U), int(user) % int(U)
    pos = torch.arange(n - TAP_ROWS, n)
    tok = torch.where(pos >= 0, ud * TAP_ROWS + pos % TAP_ROWS, torch.full_like(pos, -1))
    ids = tok.unsqueeze(-1) * pieces + torch.arange(pieces)
    ids = torch.where(tok.unsqueeze(-1) < 0, torch.full_like(ids, SKIP), ids).reshape(-1)
    out = torch.full((rows, TAP_ROWS * pieces), SKIP, dtype=torch.int64)
    out[r] = ids
    return out


def row_site(pos: int, start: int, chunk: int, sp: int, tp: int, own: bool = True) -> tuple[int, int, int]:
    """Where position ``pos`` of the chunk at ``start`` sits: (block, local row, tile row start). own: P's own rows (block q = r tp + c,
    B = chunk / (sp tp) rows); else the SP row layout (block = mesh row, chunk / sp rows, replicated over TP)."""
    o = int(pos) - int(start)
    assert 0 <= o < chunk, (pos, start, chunk)
    b = own_block(chunk, sp, tp) if own else chunk // sp
    q, l = o // b, o % b
    return q, l, l // 32 * 32


def trace_mode() -> bool:
    """PONE_TAIL_TRACE=1 (pone trace B, default off): the sink's in-chunk work is device-only and position-independent (its host
    writes and bookkeeping in ``begin_chunk``, P's chunk host half), so a zone / final chunk with the sink bound can be captured
    """
    return os.environ.get("PONE_TAIL_TRACE", "0") == "1"


ROW_WORDS = 7  # PTail's own table: the row words of o = the chunk-local offset of the request's last row (row_words)


def row_words(o: int, chunk: int, sp: int, tp: int) -> list:
    """trace mode: the page-copy offsets of chunk-local row ``o`` as words of PTail's own table (Ind(word, mul=pages a tile row)):
    own rows (block B = chunk / (sp tp)): [l // 32, q % tp, q // tp, l % 32] (q = o // B, l = o % B); the SP row layout (block
    b = chunk / sp): [l' // 32, q', l' % 32] (q' = o // b, l' = o % b). The same values ``row_site`` gives the direct path.
    """
    o, chunk = int(o), int(chunk)
    assert 0 <= o < chunk, (o, chunk)
    B, b = own_block(chunk, sp, tp), chunk // sp
    q, l = o // B, o % B
    q2, l2 = o // b, o % b
    return [l // 32, q % tp, q // tp, l % 32, l2 // 32, q2, l2 % 32]


def prev_cs_mask(user: int, U: int, rows: int) -> torch.Tensor:
    """[1, 1, rows U, 1] fp32: 1 at the decode user (prev_cs rows are sharded over the mesh rows, U a row), else 0."""
    m = torch.zeros(1, 1, rows * U, 1)
    m[0, 0, int(user)] = 1.0
    return m


# ---------------------------------------------------------------------------------------------------------------------- collectives
class PCollectives:
    """The sink's collectives on P's mesh, through P's ccl (fabric / stock as P is configured): ``gather(t, dim, axis)`` (a data move) and
    ``allsum(t)`` = the sum over every chip of a bf16 TILE [1, 1, R, W] whose rows each come from one chip (zeros elsewhere: exact).
    """

    def __init__(self, mesh):
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import ccl
        from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS

        self.tt, self.ccl, self.mesh, self.SP, self.TP = ttnn, ccl, mesh, SP_AXIS, TP_AXIS

    def gather(self, t, dim: int, axis: int):
        return self.ccl.all_gather(t, dim, axis)

    def allsum(self, t):
        ttnn, ccl = self.tt, self.ccl
        sp, tp = tuple(self.mesh.shape)
        x = ccl.tp_sum(self.mesh, t, fp32=t.dtype != ttnn.bfloat16) if tp > 1 else t
        if sp == 1:
            return x if x is not t else ttnn.clone(t)
        g = ccl.all_gather(x, 1, self.SP)  # [1, SP, R, W]
        if x is not t:
            ccl.dealloc(x)
        R, W = int(t.shape[-2]), int(t.shape[-1])
        acc = ttnn.slice(g, [0, 0, 0, 0], [1, 1, R, W])
        for k in range(1, sp):
            part = ttnn.slice(g, [0, k, 0, 0], [1, k + 1, R, W])
            nxt = ttnn.add(acc, part)
            ccl.dealloc(acc)
            ccl.dealloc(part)
            acc = nxt
        ccl.dealloc(g)
        return acc


def spec_of(t) -> str:
    """shape / dtype / layout / memory config of a device tensor (the program-cache tracker's report)."""
    try:
        mc = t.memory_config()
    except Exception:  # noqa: BLE001  (a fake / host tensor)
        mc = getattr(t, "mc", None)
    return f"{tuple(int(x) for x in t.shape)} {t.dtype} {t.layout} {mc}"


# ---------------------------------------------------------------------------------------------------------------------------- the sink
class PTail:
    """P's tail sink (P tt/tail_api.py) on rel7's model ``m`` (DSV41Model: md, U, sink.taps, tap_n, head, mc, ccl, attns).

    ``chunk``: P's chunk size (its own-rows block B = chunk / 32 on 4x8). ``tt`` / ``cc``: ttnn and the collectives (PCollectives; fakes in
    the CPU test). ``tap_layers`` / ``cs_layers``: what P's model runs (taps need 37-39, prev_cs the ratio-2 sources).
    ``sizes`` (pone M1, the 1024 lane: PONE_P_SIZES=5120,1024): every chunk size P serves; ``chunk`` is the main one. One sink for all of
    them: the load-time buffers (tap rows, select ids, prev_cs rows, the zero row) do not depend on the chunk, the geometry does (own-rows
    block B, the tap select ids, the row sites): ``bind(..., chunk=)`` picks the request's size, ``warm`` builds every size's programs.
    """

    def __init__(
        self,
        m,
        chunk: int,
        tt=None,
        cc=None,
        d_model: int = 5120,
        hc: int = 4,
        cs_width: int = 2 * HEAD_DIM,
        sizes=None,
    ):
        if tt is None:
            import ttnn as tt
        self.tt, self.m, self.md = tt, m, m.md
        self.rows, self.cols = tuple(self.md.shape)  # = P's (SP, TP) on the same mesh
        self.cc = cc if cc is not None else PCollectives(self.md)
        self.D, self.hc, self.cs_w = int(d_model), int(hc), int(cs_width)
        self.main = int(chunk)
        self.sizes = tuple(sorted({int(c) for c in (sizes or ())} | {self.main}, reverse=True))
        for c in self.sizes:
            own_block(c, self.rows, self.cols)  # (every size a whole number of tile rows a chip)
        self._geom(self.main)
        self.U = int(m.U)
        self.taps = getattr(
            getattr(m, "sink", None), "taps", None
        )  # rel7's PrefillTaps stash (None: no spec / taps off)
        self.cs_layers = tuple(L for L in PREV_CS_LAYERS if getattr(m.attns.get(L), "prev_cs", None) is not None)
        tt, md = self.tt, self.md
        rep = tt.ReplicateTensorToMesh(md)
        dram = tt.DRAM_MEMORY_CONFIG

        def zeros(shape, dtype, layout):
            return tt.from_torch(
                torch.zeros(shape), dtype=dtype, layout=layout, device=md, memory_config=dram, mesh_mapper=rep
            )

        # load-time buffers (before rel7's first capture)
        self.tap_buf = (
            [zeros([1, 1, TAP_ROWS, self.D], tt.bfloat16, tt.TILE_LAYOUT) for _ in TAP_LAYERS]
            if self.taps is not None
            else []
        )
        self.zero_row = zeros([1, self.D], tt.bfloat16, tt.ROW_MAJOR_LAYOUT)  # the embedding table's row B
        self.sel_ids = tt.from_torch(
            torch.zeros(self.rows, self.cols * TAP_ROWS, dtype=torch.int32),
            dtype=tt.uint32,
            layout=tt.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=dram,
            mesh_mapper=tt.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(self.rows, self.cols)),
        )
        self.cs_buf = {L: zeros([1, 1, 1, self.cs_w], tt.float32, tt.TILE_LAYOUT) for L in self.cs_layers}
        # trace mode (PONE_TAIL_TRACE=1): PTail's own scalar table (uint32 [1, 64], one page, replicated; the row words of the bound
        # request's last row in the current chunk, written by begin_chunk) read by its indirect page copies (P's PageCopy with this
        # table: P's ChunkScalars words stay untouched)
        self.trace = trace_mode()
        self.ttab = None
        if self.trace:
            self.ttab = tt.from_torch(
                torch.zeros(1, 64, dtype=torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                device=md,
                memory_config=dram,
                mesh_mapper=rep,
            )
        # (trace mode, part 4: the finish's per-request inputs as device data, written at bind: the taps' stash ids, the prev_cs mask)
        self.stash_ids = self.cs_mask = None
        if self.trace and self.tap_buf:
            self.stash_ids = tt.from_torch(
                torch.full((self.rows, TAP_ROWS * (self.D // ROW_W)), -1, dtype=torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                device=md,
                memory_config=dram,
                mesh_mapper=tt.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
            )
        if self.trace and self.cs_layers:
            self.cs_mask = tt.from_torch(
                torch.zeros(1, 1, self.rows * self.U, 1),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=md,
                memory_config=dram,
                mesh_mapper=tt.ShardTensor2dMesh(md, dims=(2, None), mesh_shape=(self.rows, self.cols)),
            )
        self._pcis = {}  # (trace mode) source / destination geometry -> PageCopy with self.ttab
        self.page_copy_ind = None  # (the CPU test's fake of the indirect page copy)
        # (trace mode, trackgate 12-04: the finish's first token and logits in PTail's own buffers, made by the boot warm's eager finish before
        #  rel7's first capture; a +fin trace copies into them, so it keeps nothing allocated inside its capture: _ptail_persist_outs)
        self._outs = None
        self.req = None
        self.stats = {}
        # (pone wire, DSV41_PONE_DEFER_READ=1, composed under DSV41_PONE: ``finish`` enqueues the first token / logits reads non-blocking right behind
        # the head and returns a ``PendingFirst``; the caller waits once, at the end of its step)
        self.defer_read = os.environ.get("DSV41_PONE_DEFER_READ", "0") == "1"
        self.scatter = None  # (rel7's paged_ops.paged_scatter_rows; the CPU test's fake)
        self.page_copy = None  # (P's tt/page_copy.page_copy; the CPU test's fake)
        self.probe = None  # (a test's hook: probe(label, [spec of the step's caller tensors]) after each sink step: program-cache tracking)

    def _geom(self, chunk: int) -> None:
        """The geometry the sink works on now: the bound request's chunk size (bind), else the main one."""
        self.chunk = int(chunk)
        self.B = own_block(self.chunk, self.rows, self.cols)

    def _probe(self, label: str, *ts) -> None:
        if self.probe is not None:
            self.probe(label, [spec_of(t) for t in ts])

    # ---- host
    def bind(self, user: int, n: int, want_logits: bool = False, dry: bool = False, chunk: int | None = None) -> None:
        """Before the request's first chunk: decode user ``user`` (mesh row user // U), prompt length ``n`` (the first token is
        sampled from position n - 1). ``dry``: every op of a real request runs on P's real tensors but nothing is written (stash ids all
        SKIP, the prev_cs mask all zero, tap_n untouched): the warm-up request before rel7's first capture builds every sink program with
        the real tensors' specs (wire F-W2 / store F-S10; the integration's junk warm request). ``chunk``: the P chunk size every chunk
        of this request runs at (one of ``sizes``; None: the main one)."""
        assert self.req is None, f"PTail: request {self.req} still bound"
        c = self.main if chunk is None else int(chunk)
        if c not in self.sizes:
            raise ValueError(f"PTail: chunk size {c} not built (sizes {list(self.sizes)}: PTail(..., sizes=) at load)")
        self._geom(c)
        if self.trace:  # (part 4: the finish's per-request inputs, device data before any chunk of the request)
            self._write_finish_inputs(int(user), int(n), bool(dry))
        self.req = dict(
            chunk=c,
            user=int(user),
            n=int(n),
            want_logits=bool(want_logits),
            taps_from=None,
            cs={},
            sel=None,
            tap_chunks=0,
            dry=bool(dry),
        )
        self.stats = dict(tap_rows=0, cs_rows=0)

    def unbind(self) -> None:
        """Drop the binding (an abort: the buffers are re-zeroed at the next finish / zeroed here)."""
        if self.req is not None:
            self._zero_taps()
        self.req = None
        self._geom(self.main)

    def _zero_taps(self):
        for b in self.tap_buf:
            self.tt.multiply(b, 0.0, output_tensor=b)

    def _free(self, *ts, keep=()) -> None:
        """Free each tensor once, never one that shares a buffer with ``keep`` (the caller's tensors, the load-time buffers): a full-range
        slice and a reshape may be views of their input."""
        kept = {k.buffer_address() for k in keep if k is not None and k.is_allocated()}
        kept |= {
            b.buffer_address()
            for b in self.tap_buf
            + list(self.cs_buf.values())
            + [self.zero_row, self.sel_ids]
            + [x for x in (self.ttab, self.stash_ids, self.cs_mask) if x is not None]
        }
        seen = set()
        for t in ts:
            if t is None or not t.is_allocated():
                continue
            a = t.buffer_address()
            if a in kept or a in seen:
                continue
            seen.add(a)
            self.tt.deallocate(t)

    # ---- P's hooks (tail_api)
    def begin_chunk(self, start: int, chunk: int, last) -> None:
        """trace mode: the chunk's host half (P's begin_chunk, eager and before a replay). In a zone chunk (``last`` None): the tap
        select ids of the chunk's tap rows (all the zero row when it holds none), the row words of its last row
        o = min(start + chunk, n) - 1 - start in PTail's table, and the bookkeeping the in-chunk hooks do on the direct path
        (taps chunks / rows, which chunk holds n - 1 for prev_cs). Off / no request bound / a non-zone chunk: nothing written.
        """
        r = self.req
        if not self.trace or r is None:
            return
        start, c = int(start), int(chunk)
        if c != self.chunk:
            raise RuntimeError(f"PTail: request bound at chunk {self.chunk}, P's chunk at {start} is {c}")
        zone = last is None
        r["zone"], r["prep"] = zone, start
        if not zone:
            return
        n = r["n"]
        end = min(start + c, n)
        tt = self.tt
        if self.tap_buf:
            ids = tap_select_ids(n, start, end, c, self.rows, self.cols)
            if ids is None:
                ids = torch.full((self.rows, self.cols, TAP_ROWS), self.B, dtype=torch.int64)
            else:
                r["tap_chunks"] += 1
                self.stats["tap_rows"] += int((ids < self.B).sum())
            host = tt.from_torch(
                ids.reshape(self.rows, self.cols * TAP_ROWS).to(torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                mesh_mapper=tt.ShardTensor2dMesh(self.md, dims=(0, 1), mesh_shape=(self.rows, self.cols)),
            )
            tt.copy_host_to_device_tensor(host, self.sel_ids)
            r["sel"], r["sel_any"] = start, True
        self._write_words(end - 1 - start)
        if start <= n - 1 < start + c:  # (the final chunk: its projection rows are the prev_cs rows)
            for L in self.cs_layers:
                r["cs"][L] = start
            self.stats["cs_rows"] += len(self.cs_layers)

    def _write_finish_inputs(self, user: int, n: int, dry: bool) -> None:
        tt = self.tt
        if self.stash_ids is not None:
            ids = tap_stash_ids(n, user, self.taps.Ud, self.rows, self.D)
            if dry:
                ids = torch.full_like(ids, SKIP)
            host = tt.from_torch(
                ids.to(torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                mesh_mapper=tt.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
            )
            tt.copy_host_to_device_tensor(host, self.stash_ids)
        if self.cs_mask is not None:
            host = tt.from_torch(
                prev_cs_mask(user, self.U, self.rows) * (0.0 if dry else 1.0),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                mesh_mapper=tt.ShardTensor2dMesh(self.md, dims=(2, None), mesh_shape=(self.rows, self.cols)),
            )
            tt.copy_host_to_device_tensor(host, self.cs_mask)

    def _write_words(self, o: int) -> None:
        tt = self.tt
        w = torch.zeros(1, 64, dtype=torch.int32)
        w[0, :ROW_WORDS] = torch.tensor(row_words(o, self.chunk, self.rows, self.cols), dtype=torch.int32)
        host = tt.from_torch(
            w, dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, mesh_mapper=tt.ReplicateTensorToMesh(self.md)
        )
        tt.copy_host_to_device_tensor(host, self.ttab)

    def layer_in(self, layer: int, h, start: int, end) -> None:
        r = self.req
        if r is None or not self.tap_buf or layer not in TAP_LAYERS or not hasattr(h, "streams"):
            return
        n, li = r["n"], TAP_LAYERS.index(layer)
        rows = int(h.streams.shape[-2])
        if (
            rows != self.B
        ):  # (a chunk of another size than the request was bound at: its rows would be read as this geometry's)
            raise RuntimeError(
                f"PTail: request bound at chunk {self.chunk} (own rows {self.B}) but layer {layer}'s chunk at {start} has {rows} own rows"
            )
        if self.trace:  # (device only: begin_chunk wrote the select ids; every zone chunk runs the same ops)
            if r.get("prep") != int(start) or not r.get("zone"):
                raise RuntimeError(
                    f"PTail trace mode: the zone chunk at {start} was not prepared (tail_api.begin_chunk)"
                )
            self._tap_rows(TAP_LAYERS.index(layer), h.streams)
            self._probe("tap_rows", h.streams)
            return
        end = start + self.chunk if end is None else int(end)
        if (
            r["sel"] != start
        ):  # (once a chunk: the select ids of the chunk's tap rows, a non-blocking write into the load-time table)
            ids = tap_select_ids(n, start, min(end, n), self.chunk, self.rows, self.cols)
            r["sel"], r["sel_any"] = start, ids is not None
            if ids is None:
                return
            host = self.tt.from_torch(
                ids.reshape(self.rows, self.cols * TAP_ROWS).to(torch.int32),
                dtype=self.tt.uint32,
                layout=self.tt.ROW_MAJOR_LAYOUT,
                mesh_mapper=self.tt.ShardTensor2dMesh(self.md, dims=(0, 1), mesh_shape=(self.rows, self.cols)),
            )
            self.tt.copy_host_to_device_tensor(host, self.sel_ids)
            r["tap_chunks"] += 1
            self.stats["tap_rows"] += int((ids < self.B).sum()) // 1
        if not r.get("sel_any"):
            return
        self._tap_rows(li, h.streams)
        self._probe("tap_rows", h.streams)

    def _tap_rows(self, li: int, streams) -> None:
        """mean over the 4 streams of the chip's own rows -> the tap rows it holds, selected (zero rows elsewhere) and summed over the mesh
        (every row from one chip: exact) -> added into tap_buf[li] (rows of other chunks are zero there and in this chunk's sum).
        """
        tt, D, B = self.tt, self.D, self.B
        assert self.hc == 4, self.hc
        sl = [tt.slice(streams, [0, 0, 0, k * D], [1, 1, B, (k + 1) * D]) for k in range(self.hc)]
        parts = [tt.typecast(x, tt.float32) for x in sl]  # (bf16 streams; the sum in fp32 as rel7's own_rows)
        s01, s23 = tt.add(parts[0], parts[1]), tt.add(parts[2], parts[3])
        s = tt.add(s01, s23)
        mf = tt.multiply(s, 1.0 / self.hc)
        mean = tt.typecast(mf, tt.bfloat16)
        rmt = tt.to_layout(mean, tt.ROW_MAJOR_LAYOUT)
        rm = tt.reshape(rmt, [B, D])
        table = tt.concat([rm, self.zero_row], dim=0)  # [B + 1, D]: row B = 0
        sel = tt.embedding(self.sel_ids, table, layout=tt.TILE_LAYOUT, dtype=tt.bfloat16)  # [1, 128, D]
        sel4 = tt.reshape(sel, [1, 1, TAP_ROWS, D])
        tot = self.cc.allsum(sel4)
        tt.add(self.tap_buf[li], tot, output_tensor=self.tap_buf[li])
        self._free(*sl, *parts, s01, s23, s, mf, mean, rmt, rm, table, sel, sel4, tot, keep=(streams,))

    def proj_rows(self, layer: int, p, start: int) -> None:
        r = self.req
        if r is None or layer not in self.cs_buf:
            return
        if (
            self.trace
        ):  # (device only, every zone chunk: row o of the chunk by PTail's words; the final chunk's write is the last)
            if not r.get("zone") or r.get("prep") != int(start):
                return
            row = self._row(p, None, start, own=False, ind=True)
            self.tt.copy(row, self.cs_buf[layer])
            self._probe("proj_row", p)
            self._free(row, keep=(p,))
            return
        pos = r["n"] - 1
        if not (start <= pos < start + self.chunk):
            return
        row = self._row(p, pos, start, own=False)  # [1, 1, 1, 1024] fp32 on every chip
        self.tt.copy(row, self.cs_buf[layer])
        self._probe("proj_row", p)
        self._free(row, keep=(p,))
        r["cs"][layer] = start
        self.stats["cs_rows"] += 1

    def _row(self, t, pos: int, start: int, own: bool, ind: bool = False):
        """Row ``pos`` of a chunk tensor [1, 1, rows, W] TILE (own: P's own-rows layout; else the SP row's block, replicated over TP) -> a
        new [1, 1, 1, W] TILE on every chip. POSITION-INDEPENDENT (wire F-W2 / store F-S10: no program built after rel7's first capture):
        every op has fixed shapes; the position enters only as page-copy offsets, runtime values of one prepared program per geometry
        (P's tt/page_copy.page_copy): the tile row holding the row (same local rows on every chip) -> gathered (TP then SP for own rows,
        SP only else; data moves) with the holder's tile row picked in between -> untilized -> the row's page. Exact for any dtype.
        """
        tt = self.tt
        W = int(t.shape[-1])
        wt = -(-W // 32)  # (tile pages a tile row)
        dram = tt.DRAM_MEMORY_CONFIG
        if (
            ind
        ):  # (trace mode: the offsets are words of PTail's table, the row the chunk's last: same pages, read on the device)
            from models.demos.deepseek_v41_flash_d_p.tt.indirect import Ind

            pc = self._pc_ind()
            if own:
                s_tile, s_col, s_blk, s_row = Ind(0, mul=wt), Ind(1, mul=wt), Ind(2, mul=wt), Ind(3)
            else:
                s_tile, s_col, s_blk, s_row = Ind(4, mul=wt), None, Ind(5, mul=wt), Ind(6)
        else:
            pc = self._pc()
            q, l, l0 = row_site(pos, start, self.chunk, self.rows, self.cols, own)
            s_tile, s_col, s_blk, s_row = (
                (l0 // 32) * wt,
                (q % self.cols) * wt,
                (q // self.cols if own else q) * wt,
                l - l0,
            )

        def tile_rows(shape_rows):
            return tt.allocate_tensor_on_device(tt.Shape([1, 1, shape_rows, W]), t.dtype, tt.TILE_LAYOUT, self.md, dram)

        tile = tile_rows(32)
        pc(t, tile, s_tile, 0, wt)
        if own:
            gt = self.cc.gather(tile, 2, self.cc.TP)  # [1, 1, 32 TP, W]: column c's tile row at c
            one = tile_rows(32)
            pc(gt, one, s_col, 0, wt)
            gs = self.cc.gather(one, 2, self.cc.SP)  # [1, 1, 32 SP, W]
            self._free(tile, one, gt)
        else:
            gs = self.cc.gather(tile, 2, self.cc.SP)
            self._free(tile)
        blk = tile_rows(32)
        pc(gs, blk, s_blk, 0, wt)
        rm = tt.to_layout(blk, tt.ROW_MAJOR_LAYOUT)  # [1, 1, 32, W]: one page a row
        one_rm = tt.allocate_tensor_on_device(tt.Shape([1, 1, 1, W]), t.dtype, tt.ROW_MAJOR_LAYOUT, self.md, dram)
        pc(rm, one_rm, s_row, 0, 1)
        out = tt.to_layout(one_rm, tt.TILE_LAYOUT)
        self._free(gs, blk, rm, one_rm, keep=(out,))
        return out

    def _pc_ind(self):
        """trace mode: P's PageCopy in its indirect form on PTail's own table (every offset an Ind of a PTail word, read on the device;
        one prepared program a source / destination geometry, made before rel7's first capture by warm)"""
        if self.page_copy_ind is not None:
            return self.page_copy_ind

        def pci(src, dst, s0, d0, n):
            from models.demos.deepseek_v41_flash_d_p.tt import page_copy as PCM

            key = (PCM._geo(src), PCM._geo(dst))
            hit = self._pcis.get(key)
            if hit is None:
                hit = self._pcis[key] = PCM.PageCopy(self.md, src, dst, 0, table=self.ttab)
            hit(src, dst, s0, d0, n)

        return pci

    def _pc(self):
        """P's position-independent page copy (tt/page_copy.page_copy: src pages [s0, s0 + n) -> dst pages [d0, ..), runtime offsets)."""
        if self.page_copy is None:
            from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

            self.page_copy = lambda src, dst, s0, d0, n: page_copy(src, dst, s0, d0, n)
        return self.page_copy

    def warm(
        self,
        d_model: int | None = None,
        hc: int | None = None,
        pre_w: int = 24,
        cs_rows: int | None = None,
        like: dict | None = None,
    ) -> None:
        """Build every program of the sink before rel7's first capture (store F-S10): one finish-like pass on load-time-shaped dummies with
        nothing written (tap select ids all the zero row, stash ids all SKIP, prev_cs mask all zero: prev_cs * 1 + new * 0 = prev_cs),
        tap_n untouched. Allocates and frees its dummies. Every size of ``sizes`` (its own geometry's programs); ``like`` (P's real
        tensors) applies to the size whose own rows match its streams, the others get default-spec dummies."""
        assert self.req is None, f"PTail.warm: request {self.req} bound"
        try:
            for c in self.sizes:
                self._geom(c)
                lk = like
                if like and "streams" in like and int(like["streams"].shape[-2]) != self.B:
                    lk = None
                self._warm_one(d_model, hc, pre_w, cs_rows if c == self.main else None, lk)
        finally:
            self._geom(self.main)

    def _warm_one(self, d_model, hc, pre_w, cs_rows, like) -> None:
        tt, md = self.tt, self.md
        D, hc = self.D, self.hc
        dram, rep = tt.DRAM_MEMORY_CONFIG, tt.ReplicateTensorToMesh(md)

        like = like or {}

        def dev(shape, dtype, key=None):
            t = like.get(
                key
            )  # (``like``: P's real tensors whose spec (shape, dtype, layout, memory config) the dummy copies)
            if t is not None:
                return tt.zeros(
                    [int(x) for x in t.shape],
                    dtype=t.dtype,
                    layout=t.layout,
                    device=md,
                    memory_config=t.memory_config(),
                )
            return tt.from_torch(
                torch.zeros(shape), dtype=dtype, layout=tt.TILE_LAYOUT, device=md, memory_config=dram, mesh_mapper=rep
            )

        streams = dev([1, 1, self.B, hc * D], tt.bfloat16, "streams")
        pre = dev([1, 1, self.B, pre_w], tt.float32, "pre")
        ind = self.trace
        if ind:  # (trace mode: the indirect copies' programs, on the table words of row 0)
            self._write_words(0)
        if self.tap_buf:
            host = tt.from_torch(
                torch.full((self.rows, self.cols * TAP_ROWS), self.B, dtype=torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                mesh_mapper=tt.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(self.rows, self.cols)),
            )
            tt.copy_host_to_device_tensor(host, self.sel_ids)
            self._tap_rows(0, streams)  # (adds zero rows: tap_buf unchanged)
            idd = tt.from_torch(
                torch.full((self.rows, TAP_ROWS * (D // ROW_W)), -1, dtype=torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                device=md,
                memory_config=dram,
                mesh_mapper=tt.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
            )
            scatter = self.scatter
            if scatter is None:
                from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as PO

                scatter = PO.paged_scatter_rows
            rmt = tt.to_layout(self.tap_buf[0], tt.ROW_MAJOR_LAYOUT)
            rm = tt.reshape(rmt, [1, 1, TAP_ROWS * (D // ROW_W), ROW_W])
            scatter(self.taps.stash, rm, idd, base_offset=0)  # (all SKIP: nothing written)
            self._free(rmt, rm, idd)
            self._zero_taps()  # (finish's in-place multiply by 0: the one program G2a's tracker saw built late, 12-03 g2a_c / g2a_d)
        st = self._row(streams, 0, 0, own=True, ind=ind)
        pr = self._row(pre, 0, 0, own=True, ind=ind)
        st32 = tt.typecast(st, tt.float32)
        s4 = tt.reshape(st32, [1, 1, hc, D])
        p4 = tt.slice(pr, [0, 0, 0, 0], [1, 1, 1, hc])
        logits = self.m.head.forward(s4, p4)
        tok = self.m.head.sample_global(logits, self.m.mc, self.m.ccl)
        # (trackgate 12-04: trace mode's persistent finish outputs made here, before rel7's first capture, with their copy programs)
        if self.trace:
            self._persist_outs(tok, logits)  # (frees tok / logits)
            self._free(st, pr, st32, s4, p4)
        else:
            self._free(st, pr, st32, s4, p4, logits, tok)
        if self.cs_buf:
            p = dev([1, 1, cs_rows or self.chunk // self.rows, self.cs_w], tt.float32, "p")
            row = self._row(p, 0, 0, own=False, ind=ind)
            L0 = self.cs_layers[0]
            tt.copy(row, self.cs_buf[L0])
            mk = tt.from_torch(
                torch.zeros(1, 1, self.rows * self.U, 1),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=md,
                memory_config=dram,
                mesh_mapper=tt.ShardTensor2dMesh(md, dims=(2, None), mesh_shape=(self.rows, self.cols)),
            )
            neg = tt.neg(mk)
            keep = tt.add(neg, 1.0)
            pc_ = self.m.attns[L0].prev_cs
            new = tt.repeat(self.cs_buf[L0], [1, 1, self.U, 1])
            a, b = tt.multiply(pc_, keep), tt.multiply(new, mk)
            upd = tt.add(a, b)
            tt.copy(upd, pc_)  # (= prev_cs: the mask is all zero)
            self._free(p, row, mk, neg, keep, new, a, b, upd, keep=(pc_,))
        self._free(streams, pre)

    # ---- after the request's last chunk
    def finish(self, last_out, last_start: int) -> tuple[int, torch.Tensor | None]:
        """``last_out``: P's last layer output of the chunk at ``last_start`` holding position n - 1 (DevH, the caller frees it). Writes the
        taps (+ tap_n), prev_cs; returns (first token, logits row [vocab] or None) as rel7's prefill result (dsv41_model ``_res``).
        """
        r = self.req
        assert r is not None, "PTail.finish: no request bound"
        if self.trace:  # (part 4: the device half, capturable as its own trace, then the host half)
            self.finish_check(last_start)
            tok_t, logits = self.finish_device(last_out)
            return self.finish_host(tok_t, logits, own=False)  # (PTail's persistent outputs: never freed)
        tt, m = self.tt, self.m
        n, user = r["n"], r["user"]
        mrow = user // self.U
        dry = r.get("dry", False)
        if self.tap_buf:
            ids = tap_stash_ids(n, user, self.taps.Ud, self.rows, self.D)
            if dry:  # (a dry request writes no stash row)
                ids = torch.full_like(ids, SKIP)
            idd = tt.from_torch(
                ids.to(torch.int32),
                dtype=tt.uint32,
                layout=tt.ROW_MAJOR_LAYOUT,
                device=self.md,
                memory_config=tt.DRAM_MEMORY_CONFIG,
                mesh_mapper=tt.ShardTensor2dMesh(self.md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
            )
            scatter = self.scatter
            if scatter is None:
                from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as PO

                scatter = PO.paged_scatter_rows
            for li, b in enumerate(self.tap_buf):
                rmt = tt.to_layout(b, tt.ROW_MAJOR_LAYOUT)
                rm = tt.reshape(rmt, [1, 1, TAP_ROWS * (self.D // ROW_W), ROW_W])
                scatter(self.taps.stash, rm, idd, base_offset=li * self.taps.S10)
                self._free(rmt, rm)
            self._free(idd)
            if not dry:
                m.tap_n[user] = n
            self._zero_taps()
            self._probe("taps_scatter")
        # first token: rel7's head on P's row n - 1 (the 4 streams + pre, the packed boundary of T1Bridge._put / audit F6)
        D, hc = self.D, self.hc
        st = self._row(last_out.streams, n - 1, last_start, own=True)  # [1, 1, 1, hc D]
        self._probe("row_streams", last_out.streams)
        pr = self._row(last_out.pre, n - 1, last_start, own=True)  # [1, 1, 1, >= hc]
        self._probe("row_pre", last_out.pre)
        st32 = tt.typecast(st, tt.float32) if st.dtype != tt.float32 else st
        streams = tt.reshape(st32, [1, 1, hc, D])
        pre = tt.slice(pr, [0, 0, 0, 0], [1, 1, 1, hc])
        logits = m.head.forward(streams, pre)
        self._probe("head", streams, pre)
        tok_t = m.head.sample_global(logits, m.mc, m.ccl)
        self._probe("sample", logits)
        if self.defer_read:
            pend = PendingFirst(self, tok_t, logits, mrow, r["want_logits"])
            self._free(st, st32, streams, pr, pre, keep=(last_out.streams, last_out.pre, logits, tok_t))
        else:
            devs = tt.get_device_tensors(tok_t)
            tok = int(tt.to_torch(devs[mrow * self.cols]).reshape(-1)[0])
            row = None
            if r["want_logits"]:
                row = m.head.gather_logits(logits)[mrow].clone()
            self._free(st, st32, streams, pr, pre, logits, tok_t, keep=(last_out.streams, last_out.pre))
        # prev_cs of the ratio-2 sources on the user's row: masked update (rel7 prefill_handoff's rule)
        if self.cs_buf:
            mk = tt.from_torch(
                prev_cs_mask(user, self.U, self.rows) * (0.0 if dry else 1.0),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=self.md,
                memory_config=tt.DRAM_MEMORY_CONFIG,
                mesh_mapper=tt.ShardTensor2dMesh(self.md, dims=(2, None), mesh_shape=(self.rows, self.cols)),
            )
            neg = tt.neg(mk)
            keep = tt.add(neg, 1.0)
            self._free(neg)
            for L in self.cs_layers:
                if L not in r["cs"]:
                    raise RuntimeError(
                        f"PTail.finish: no projection row of layer {L} at position {n - 1} (did P run layer {L}'s last chunk?)"
                    )
                pc = m.attns[L].prev_cs
                new = tt.repeat(self.cs_buf[L], [1, 1, self.U, 1])
                a, b = tt.multiply(pc, keep), tt.multiply(new, mk)
                upd = tt.add(a, b)
                tt.copy(upd, pc)
                self._free(new, a, b, upd, keep=(pc,))
            self._free(keep, mk)
        self._probe("prev_cs")
        self.req = None
        self._geom(self.main)
        return pend if self.defer_read else (tok, row)


def _ptail_finish_check(self, last_start: int) -> None:
    """trace mode: finish_device's preconditions on the host (the caller that REPLAYS the finish trace checks them too: a replay runs no
    Python): the request's final chunk was the last one prepared (PTail's row words are its), and its projection rows were taken.
    """
    r = self.req
    assert r is not None, "PTail.finish: no request bound"
    if r.get("prep") != int(last_start):
        raise RuntimeError(f"PTail trace mode: finish at {last_start}, but the last prepared chunk is {r.get('prep')}")
    missing = [L for L in self.cs_layers if L not in r["cs"]]
    if missing:
        raise RuntimeError(f"PTail.finish: no projection row of layers {missing} at position {r['n'] - 1}")


def _ptail_finish_device(self, last_out):
    """trace mode (part 4): finish's DEVICE half, position- and request-independent (its inputs are device data: PTail's row words of the
    final chunk, the stash ids and the prev_cs mask written at bind), so one trace per final-chunk key serves every request: the taps into
    rel7's stash (+ the buffers zeroed), the head on row n - 1 (indirect copies), the global sample, the masked prev_cs update. -> (token
    tensor, logits): the outputs a capture keeps; nothing else of it outlives the call. last_out is the caller's (never freed).
    """
    tt, m = self.tt, self.m
    D, hc = self.D, self.hc
    if self.tap_buf:
        scatter = self.scatter
        if scatter is None:
            from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as PO

            scatter = PO.paged_scatter_rows
        for li, b in enumerate(self.tap_buf):
            rmt = tt.to_layout(b, tt.ROW_MAJOR_LAYOUT)
            rm = tt.reshape(rmt, [1, 1, TAP_ROWS * (D // ROW_W), ROW_W])
            scatter(self.taps.stash, rm, self.stash_ids, base_offset=li * self.taps.S10)
            self._free(rmt, rm)
        self._zero_taps()
        self._probe("taps_scatter")
    st = self._row(last_out.streams, None, None, own=True, ind=True)  # [1, 1, 1, hc D]
    self._probe("row_streams", last_out.streams)
    pr = self._row(last_out.pre, None, None, own=True, ind=True)
    self._probe("row_pre", last_out.pre)
    st32 = tt.typecast(st, tt.float32) if st.dtype != tt.float32 else st
    streams = tt.reshape(st32, [1, 1, hc, D])
    pre = tt.slice(pr, [0, 0, 0, 0], [1, 1, 1, hc])
    logits = m.head.forward(streams, pre)
    self._probe("head", streams, pre)
    tok_t = m.head.sample_global(logits, m.mc, m.ccl)
    self._probe("sample", logits)
    self._free(st, st32, streams, pr, pre, keep=(last_out.streams, last_out.pre, logits, tok_t))
    tok_t, logits = self._persist_outs(tok_t, logits)
    if self.cs_buf:
        mk = self.cs_mask
        neg = tt.neg(mk)
        keep = tt.add(neg, 1.0)
        self._free(neg)
        for L in self.cs_layers:
            pc = m.attns[L].prev_cs
            new = tt.repeat(self.cs_buf[L], [1, 1, self.U, 1])
            a, b = tt.multiply(pc, keep), tt.multiply(new, mk)
            upd = tt.add(a, b)
            tt.copy(upd, pc)
            self._free(new, a, b, upd, keep=(pc,))
        self._free(keep)
    self._probe("prev_cs")
    return tok_t, logits


def _ptail_finish_host(self, tok_t, logits, own: bool = True):
    """trace mode (part 4): finish's HOST half after its device half (eager or replayed): tap_n, the first token / logits read (blocking,
    or a PendingFirst under DSV41_PONE_DEFER_READ), the binding dropped. ``own`` (eager: True) frees the token / logits after the read; a
    replayed finish trace's outputs are the trace's (own=False: read, never freed, by this or a PendingFirst)."""
    r = self.req
    tt, m = self.tt, self.m
    n, user = r["n"], r["user"]
    mrow = user // self.U
    if self.tap_buf and not r.get("dry", False):
        m.tap_n[user] = n
    if self.defer_read:
        res = PendingFirst(self, tok_t, logits, mrow, r["want_logits"])
        if not own:
            res.dev = []
    else:
        devs = tt.get_device_tensors(tok_t)
        tok = int(tt.to_torch(devs[mrow * self.cols]).reshape(-1)[0])
        row = m.head.gather_logits(logits)[mrow].clone() if r["want_logits"] else None
        if own:
            self._free(logits, tok_t)
        res = (tok, row)
    self.req = None
    self._geom(self.main)
    return res


def _ptail_persist_outs(self, tok_t, logits):
    """trace mode (trackgate, coordinator 12-04): the finish's first token and logits -> PTail's persistent buffers (copied on the device),
    the fresh ones freed: a +fin trace then keeps nothing allocated inside its capture (its outputs were trace-owned DRAM buffers allocated
    after rel7's first capture and alive at rel7's replays). The buffers (the token's and the logits' shape / dtype / layout / memory config,
    the same at every chunk size) are made by the first finish, which must run eager before any capture (the boot warm's dry request,
    before rel7's first capture); that first call also checks the copies bitwise against their sources once (a device read). One pair
    serves every request and every +fin trace: a finish's reads (PendingFirst's non-blocking reads, or the blocking path) are enqueued
    right behind it, before the next finish can write them. -> (token, logits): PTail's buffers (the caller never frees them).
    """
    tt = self.tt
    first = self._outs is None
    if first:
        from models.demos.deepseek_v41_flash_d_p.tt.p_trace_set import capturing

        if capturing():
            raise RuntimeError(
                "PTail: the finish's output buffers are made by an eager finish before any capture (the boot warm's dry request); "
                "a capture would keep them inside its trace"
            )
        self._outs = tuple(
            tt.allocate_tensor_on_device(tt.Shape(list(t.shape)), t.dtype, t.layout, self.md, t.memory_config())
            for t in (tok_t, logits)
        )
    tok_o, lg_o = self._outs
    tt.copy(tok_t, tok_o)
    tt.copy(logits, lg_o)
    if first:
        bad = [name for name, a, b in (("token", tok_t, tok_o), ("logits", logits, lg_o)) if not _same_bits(tt, a, b)]
        if bad:
            raise RuntimeError(f"PTail: the persistent finish output copies differ from their sources: {bad}")
    self._free(tok_t, logits, keep=(tok_o, lg_o))
    return tok_o, lg_o


def _same_bits(tt, a, b) -> bool:
    """every chip's copy of ``a`` equals ``b``'s, bit for bit (one-time check of _ptail_persist_outs)"""
    for x, y in zip(tt.get_device_tensors(a), tt.get_device_tensors(b)):
        hx, hy = tt.to_torch(x), tt.to_torch(y)
        if hx.dtype.is_floating_point:
            hx, hy = hx.float().contiguous().view(torch.int32), hy.float().contiguous().view(torch.int32)
        if hx.shape != hy.shape or not torch.equal(hx, hy):
            return False
    return True


PTail.finish_check = _ptail_finish_check
PTail.finish_device = _ptail_finish_device
PTail.finish_host = _ptail_finish_host
PTail._persist_outs = _ptail_persist_outs


class PendingFirst:
    """``PTail.finish`` under DSV41_PONE_DEFER_READ=1: the first token (and the logits row when wanted) of a request, read NON-blocking (whole-mesh
    ``from_device``, as rel7's ``post_chunk_prefetch``, d88f51e1b9a) right behind the head, then an event. ``result()`` waits on that event once
    (the mesh command queue's completion reader handles reads and events in order: the host copies are complete), converts the host copies
    exactly as the blocking path does, frees the token / logits device tensors and returns (token, logits row or None). Call it before
    rel7's next capture / replay (the adapter does: at the end of the prefill step), and before dropping the object (the host copies are
    the read's destination)."""

    def __init__(self, tail, tok_t, logits, mrow, want_logits):
        tt = tail.tt
        self.tail, self.mrow, self._res, self.wait_ms = tail, int(mrow), None, None
        self.dev = [tok_t, logits]
        self.tk_h = tt.from_device(tok_t, blocking=False)
        self.lg_h = tt.from_device(logits, blocking=False) if want_logits else None
        self.ev = tt.record_event(tail.md, 0)

    def result(self):
        if self._res is None:
            tt, t = self.tail.tt, self.tail
            t0 = time.perf_counter()
            tt.event_synchronize(self.ev)
            self.wait_ms = round(1e3 * (time.perf_counter() - t0), 3)
            tok = int(tt.to_torch(tt.get_device_tensors(self.tk_h)[self.mrow * t.cols]).reshape(-1)[0])
            row = t.m.head.gather_logits(self.lg_h)[self.mrow].clone() if self.lg_h is not None else None
            t._free(*self.dev)
            self.dev, self.tk_h, self.lg_h = [], None, None
            self._res = (tok, row)
        return self._res


# ------------------------------------------------------------------------------------------------------------------ test utility
def l1_floor(mesh, nbytes: int):
    """Tests: occupy the top ``nbytes`` of every worker core's L1 (one HEIGHT_SHARDED L1 buffer: L1 buffers sit at the top) the way
    rel7's persistent L1 (global semaphores, CCL buffers) does in rel7's process, so a P op whose CBs would cross rel7's buffers fails
    in a mock / device test without rel7's model (wire r3, 12-03: 1,479,872 = the lowest L1 buffer with rel7 + P in one process).
    Keep the returned tensor alive for the test."""
    import ttnn

    if int(nbytes) <= 0:
        return None
    grid = mesh.compute_with_storage_grid_size()
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    words = int(nbytes) // 4
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([grid.x * grid.y, words]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )


# ------------------------------------------------------------------------------------------------------------------------------- driver
def run_request(
    p_model,
    state,
    tokens: torch.Tensor,
    n: int,
    tail: PTail | None,
    user: int = 0,
    want_logits=False,
    store=None,
    on_chunk=None,
    pad_id: int = 0xFFFFFFFF,
    dry: bool = False,
    start: int = 0,
    carry_from: int | None = None,
):
    """One request through P's model directly (the harness path; the server path is PInProc): DECODER_SKIP=exact with the tail zone
    (zone_plan), the tail sink bound at the model's chunk size (taps / prev_cs during the chunks, the first token at the end;
    ``p_model``: a main model or a PONE_P_SIZES sibling, build_size). ``store``: the PagedPStore (bound by
    the caller) gets each chunk's ids. Returns (token, logits row | None, plan); without ``tail`` returns (None, None, plan) and leaves the
    last output to ``on_chunk``."""
    from models.demos.deepseek_v41_flash_d_p.tt import tail_api

    C = p_model.chunk
    # (``start`` / ``carry_from``: a request resumed at start, its decoder carry restored there: apc's resume contract row 6; tokens are
    # the whole prompt [0, n), the chunks read tokens[lo:hi])
    plan = zone_plan(
        n, C, start=start, exact_rows=p_model.exact_rows() if p_model.decoder else 2668, carry_from=carry_from
    )
    prev = tail_api.install(tail) if tail is not None else None
    if tail is not None:
        tail.bind(
            user, n, want_logits, dry=dry, chunk=C
        )  # (the model's size: a PONE_P_SIZES sibling binds its own geometry)
    try:
        out, last_lo = None, plan[-1][0]
        for lo, hi, last in plan:
            if store is not None:
                store.chunk(lo, hi, C)
            ids = torch.full((C,), pad_id, dtype=torch.int64)
            ids[: hi - lo] = tokens[lo:hi]
            state.note_tokens(ids, lo, hi)
            # (``valid``: the chunk's real end for P's chunk scalars, as the served adapter passes it: without it a partial chunk's Ind words
            #  use start + chunk (eager falls back to its host values; a capture / replay would not), and its device-scalar forms
            #  (END_MASK) are declared only at their first real partial chunk: tail CLASS_AB runs 1-2)
            p_model.begin_chunk(ids, lo, last=last, valid=hi - lo)
            h = p_model.embed(ids, lo)
            for i in p_model.layers:
                h2 = p_model.layer(i, h, lo, state, end=hi)
                p_model.free(h)
                h = h2
            if on_chunk is not None:
                on_chunk(lo, hi, last, h)
            if lo == last_lo:
                out = h
            else:
                p_model.free(h)
        res = (None, None)
        if tail is not None:
            res = tail.finish(out, last_lo)
        p_model.free(out)
        return res[0], res[1], plan
    except BaseException:
        if tail is not None:
            tail.unbind()
        raise
    finally:
        if tail is not None:
            tail_api.install(prev)
