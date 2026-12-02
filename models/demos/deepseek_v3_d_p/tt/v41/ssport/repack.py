# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: ssinghal's per-user KV state (``extract.user_state``) -> OUR prefill -> decode hand-off tensors (the contract of
``tt/v41/kv_export.py`` / tt-blaze ``deepseek_v4_1_flash_4_GLX/kv_migration.py``), for a hand-off boundary E (a multiple of 128;
the ring replays tokens [E, n) itself). No ttnn, no device.

``repack`` -> natural-order tensors of ONE user (slot):

    swa    [2,  1, 256, 512]  layers 0, 1        ring rows (E-128..E-1) % 256 = the last 128 positions in order, other rows 0
    win    [38, 1, 256, 512]  layers 2..39       same ring layout (decoder=False: [19, ...] layers 2..20, the ring then replays >= 2541)
    carry  [40, 128, 512]     every layer        positions E-128..E-1 in order (what kv_export._write_window / fill_cache_for_user_ take)
    ent2   [3,  1, E/2, 512]  sources 2 / 8 / 14 entries w < E/2 (post-norm, RoPE'd at 2w on dims 448..511)
    ent1   [1,  1, E,   512]  source 20          entries w < E
    idx2   [3,  1, E/2, 128]  owners 2 / 8 / 14  index keys (RoPE'd on dims 64..127, no Hadamard; THEIRS are also fp4-simulated)
    idx1   [1,  1, E,   128]  owner 20           (24 / 28 / 32 / 36 read layer 20's keys through the table)

``export_layout`` -> the same rows as one slot of a ``V41KvExport`` (capacity S rows / ratio), plain or DS41F-0138 CP2
chip-major (kv_export.py:59-99, :307-317, :338-378), for host-side comparison with ``kv_export.read_back`` or a host upload.

Values stay bf16: their pool rows are fp8_e4m3 (exact in bf16) and their keys bfp8 (exact in bf16); the export's own casts
(swa / idx -> bfp8 at upload) are the ones our prefill applies too.
"""

from __future__ import annotations

import torch

RING = 256  # kv_export.py:51, kv_migration.py:44
CARRY = 128  # the attention window: the carry the export writes at (E - 128) % 256 (kv_export.py:270-273)
HEAD_DIM = 512
IDX_DIM = 128
ALIGN = 128
N_LAYERS = 40
SWA_LAYERS = (0, 1)
SOURCES2 = (2, 8, 14)
SOURCE1 = 20
FIRST_DECODER = 20  # V41Config.first_decoder_layer (= candidate_source_layer)


def handoff_end(n: int, align: int = ALIGN, rule: str = "ttdgen") -> int:
    """The migrated prefix E for an n-token prompt. ``ttdgen`` (default): tt-d-gen's PD_DISAGG rule with pd_migrate_tail = 0 --
    every whole block strictly below the prompt end, (n - 1) // align * align (engine prefix_indexer.hpp:75-78, types.hpp:308-316),
    so the ring always replays >= 1 token and produces the first token itself. ``floor``: n // align * align (equal unless
    n % align == 0; then nothing is replayed and the first token must come from elsewhere)."""
    n = int(n)
    if rule == "ttdgen":
        return (n - 1) // align * align if n > 0 else 0
    if rule == "floor":
        return n // align * align
    raise ValueError(rule)


def _merge(pieces):
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in pieces if int(b) > int(a)):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def covered(pieces, a: int, b: int) -> bool:
    """[a, b) inside the union of the computed intervals?"""
    for x, y in _merge(pieces):
        if x <= a and b <= y:
            return True
    return a >= b


def ring_rows_of(E: int) -> torch.Tensor:
    """Ring rows of positions E-128 .. E-1 (in order)."""
    return torch.arange(E - CARRY, E) % RING


def repack(
    state: dict,
    E: int | None = None,
    *,
    rule: str = "ttdgen",
    decoder: bool = True,
    capacity: int | None = None,
    require_coverage: bool = True,
    dtype=torch.bfloat16,
) -> dict:
    """``state``: ``extract.user_state`` output (or the same dict built from any source). ``E`` default ``handoff_end(n, rule)``.
    ``capacity`` S: pad the entry / key tensors to S / ratio rows (the export's per-slot rows). ``require_coverage``: refuse when
    the window positions [E - 128, E) are not inside the logged computed intervals (``state["pieces"]``; None = unknown, accepted
    with a note)."""
    n = int(state["n"])
    E = handoff_end(n, rule=rule) if E is None else int(E)
    assert E % ALIGN == 0, f"E {E} is not a multiple of {ALIGN}"
    assert CARRY <= E <= n, f"E {E} outside [{CARRY}, n={n}] (a prompt with E < 128 is served by the ring alone)"
    layers = [int(L) for L in state["layers"]]
    assert layers == list(range(N_LAYERS)), f"need all {N_LAYERS} layers, state has {layers}"
    win = state["window"]
    lo = int(state["win_lo"])
    assert tuple(win.shape) == (N_LAYERS, n - lo, HEAD_DIM), (tuple(win.shape), n, lo)
    assert E - CARRY >= lo, (
        f"window rows of positions [{E - CARRY}, {E}) needed but the state holds [{lo}, {n}) "
        f"(ring rows {state.get('meta', {}).get('ring_rows')}: a 128-row ring cannot serve E < n; build with DSV41_RING_ROWS >= 256)"
    )
    notes = []
    pieces = state.get("pieces")
    if pieces is None:
        notes.append(
            "coverage UNVERIFIED: no piece log (install_capture not active); a prefix-cache hit could leave stale ring rows"
        )
    elif not covered(pieces, E - CARRY, E):
        msg = f"window positions [{E - CARRY}, {E}) were not all computed by this request (computed {_merge(pieces)})"
        if require_coverage:
            raise AssertionError(msg + ": prefix-cache hit inside the last 256 positions; resend without a prefix hit")
        notes.append(msg)

    carry = win[:, E - CARRY - lo : E - lo].to(dtype).contiguous()  # [40, 128, 512]
    rr = ring_rows_of(E)
    ring = torch.zeros(N_LAYERS, RING, HEAD_DIM, dtype=dtype)
    ring[:, rr] = carry
    win_layers = list(range(2, N_LAYERS if decoder else FIRST_DECODER + 1))

    def ent(src, ratio, width, table):
        t = table[src]
        k = E // ratio
        assert int(t.shape[0]) >= k and int(t.shape[1]) == width, (src, tuple(t.shape), k)
        rows = k if capacity is None else int(capacity) // ratio
        assert rows >= k, (rows, k)
        out = torch.zeros(rows, width, dtype=dtype)
        out[:k] = t[:k].to(dtype)
        return out

    lat, keys = state["latent"], state["index_k"]
    out = dict(
        swa=ring[list(SWA_LAYERS)].unsqueeze(1).contiguous(),
        win=ring[win_layers].unsqueeze(1).contiguous(),
        carry=carry,
        ent2=torch.stack([ent(s, 2, HEAD_DIM, lat) for s in SOURCES2]).unsqueeze(1),
        ent1=ent(SOURCE1, 1, HEAD_DIM, lat)[None, None],
        idx2=torch.stack([ent(s, 2, IDX_DIM, keys) for s in SOURCES2]).unsqueeze(1),
        idx1=ent(SOURCE1, 1, IDX_DIM, keys)[None, None],
        E=E,
        n=n,
        decoder=decoder,
        win_layers=win_layers,
        notes=notes,
    )
    toks = state.get("tokens")
    if toks is not None:
        out["tokens"] = toks[:n].clone()
        out["replay_tokens"] = toks[E:n].clone()  # what the ring must replay before decoding
    return out


# ---- the export's slot layout (plain / CP2) ------------------------------------------------------------------------------------
def cp2_rows(rows: torch.Tensor, gran: int, half: int) -> torch.Tensor:
    """[..., N, W] logical rows -> [..., 2 * half, W] chip-major: row w on chip (w // gran) % 2 at local (w // (2 gran)) * gran + w % gran,
    placed at c * half + local (kv_export._chip_major + the c * S2 + e0 / 2 writes of _write_entry_rows, kv_export.py:91-99 / :366-378).
    """
    N = int(rows.shape[-2])
    w = torch.arange(N)
    c = (w // gran) % 2
    local = (w // (2 * gran)) * gran + w % gran
    assert N == 0 or int(local.max()) < half, (N, gran, half)
    out = torch.zeros(*rows.shape[:-2], 2 * half, rows.shape[-1], dtype=rows.dtype)
    out[..., c * half + local, :] = rows
    return out


def cp2_rows_inverse(row: int, gran: int, half: int) -> int:
    """export row c * half + local -> logical row w (inverse of ``cp2_rows``)."""
    c, local = divmod(int(row), int(half))
    return (local // gran) * 2 * gran + c * gran + local % gran


def export_layout(packed: dict, capacity: int, *, cp2: bool = False, cp2_idx: bool = True, idx_gran: int = 512) -> dict:
    """One slot of the export tensors (shapes of ``allocate_v41_kv_export`` with num_users = 1, kv_export.py:226-267). ``cp2``:
    DS41F-0138 chip-major (V41_EXPORT_CP2=1): window ring 8-row blocks (kv_export.py:307-317), entries 8-row blocks, index keys
    ``idx_gran``-row blocks (8 x V41_EXPORT_IDX_SHARD, default 512; must equal the ring's 8 x DSV41_INDEXER_SHARD_ROWS) unless
    ``cp2_idx`` is False (V41_EXPORT_CP2_IDX=0: keys at their global rows)."""
    S = int(capacity)
    E = int(packed["E"])
    assert S % 64 == 0 and S >= E, (S, E)

    def pad(t, rows):
        out = torch.zeros(*t.shape[:-2], rows, t.shape[-1], dtype=t.dtype)
        k = min(rows, int(t.shape[-2]))
        out[..., :k, :] = t[..., :k, :]
        return out

    ent2, ent1 = pad(packed["ent2"], S // 2), pad(packed["ent1"], S)
    idx2, idx1 = pad(packed["idx2"], S // 2), pad(packed["idx1"], S)
    win = packed["win"]
    if cp2:
        win = cp2_rows(win, 8, RING // 2)
        ent2, ent1 = cp2_rows(ent2, 8, S // 4), cp2_rows(ent1, 8, S // 2)
        if cp2_idx:
            idx2, idx1 = cp2_rows(idx2, idx_gran, S // 4), cp2_rows(idx1, idx_gran, S // 2)
    return dict(swa=packed["swa"], win=win, ent2=ent2, ent1=ent1, idx2=idx2, idx1=idx1)
