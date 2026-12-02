# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read ONE user's KV state out of ssinghal's DeepSeek-V4.1-Flash server (release 0.25.0) -- runs INSIDE that server process
(the ssport hook, ``hook/sitecustomize.py``: ``M`` = the ``DeepseekV41ForCausalLM`` returned by ``initialize_vllm_model``).

What is read (MAPPING.md has the file:line evidence for every claim):

* window rows of all 40 layers: the per-user ring region of the paged pool. Ring row of (ring slot l, in-row user u, position p)
  = ``ring_origin + (l * U + u) * R + p % R`` (paged_ops.py:16, :145-146; written by prefill_handoff.py:85-86 + :215). R =
  ``pool.ring_rows`` (288 on a spec build: spec_policy.py:22 / :195-196; 128 on a plain build). ring slot l of layer L =
  ``M.m.attns[L].ring_slot`` (= its index in ``layer_ids``: dsv41_model.py:245). Only the last ``min(256, R)`` positions are read.
* compressed latents of the kv sources 2 / 8 / 14 / 20 through the user's page table (paged_ops.py:15, kv_paged.py:214-236):
  entry j of source s (ratio r_s) -> ``page_table[j // (128 / r_s)] * 320 + off_s + j % (128 / r_s)``, off = 0 / 64 / 128 / 192.
* index keys of the owners 2 / 8 / 14 / 20 from the DECODE key slab after ``flush_key_exports`` (the hand-off from the
  prefill key FIFO is lazy: dsv41_model.py:1677-1735). Column-sharded slab (DSV41_IDX_KEY_SHARD=1, the b16-1m entry): entry e
  on mesh column e % 8 at local row e // 8 (indexer.py:459-474); replicated slab otherwise.

All pool reads go through THEIR ``prefix_cache.gather_pool_rows`` (prefix_cache.py:412: ``paged_gather_rows`` for an fp8 pool,
whose fp8 -> bf16 conversion is exact incl. subnormals, paged_ops.py:388-391), from device ``r * cols`` (column 0 of mesh row r;
the pool is replicated over the 8 columns). Device index of (mesh row r, column c) = ``r * cols + c`` (their own reads:
prefix_cache.py:399, prefill_handoff.py:405).

WHEN to read: before ``release_request`` frees the pages (dsv41_model.py:1177-1183: pages released, the user re-admitted with
one page that a filler decode step then writes at position 0; the pending key export is dropped). ``install_capture`` wraps
``M.release_request`` so the state is read right before the release -- send the hand-off requests with ``max_tokens=1`` and
fetch them from ``CAPTURED`` afterwards. Device ops here (gathers, slab reads) allocate and free small buffers on the engine
thread while no trace is replaying -- the same pattern as their APC snapshot path.

Assumptions (asserted where checkable): (4, 8) mesh, ``M.m.U`` users per mesh row, global model user p = mesh row p // U, in-row
u = p % U; pool replicated over columns; no KV sequence sharding (KV_SEQSHARD_DESIGN.md: design only).
"""

from __future__ import annotations

import time

import torch

HEAD_DIM = 512
IDX_DIM = 128
PAGE_TOKENS = 128  # paged_ops.py:27
PAGE_ROWS = 320  # paged_ops.py:31
SOURCES = (2, 8, 14, 20)  # paged_ops.py:28
SRC_RATIO = {2: 2, 8: 2, 14: 2, 20: 1}  # paged_ops.py:29
SRC_OFF = {2: 0, 8: 64, 14: 128, 20: 192}  # paged_ops.py:30
WIN_KEEP = 256  # positions of the ring read: our hand-off needs [E - 128, E) with E >= n - 128

CAPTURED: dict = {}  # install_capture's default store: key -> user_state dict


# ---- pure index math (CPU-tested in test_ssport_repack.py) -------------------------------------------------------------------
def device_index(row: int, col: int, cols: int = 8) -> int:
    """mesh (row, col) -> index into ttnn.get_device_tensors(t) (row-major mesh order)."""
    return int(row) * int(cols) + int(col)


def ring_pool_rows(
    ring_origin: int, ring_slot: int, users_per_row: int, u: int, ring_rows: int, positions
) -> torch.Tensor:
    """Physical pool rows holding positions ``positions`` of in-row user ``u`` in ring region ``ring_slot`` (paged_ops.py:16)."""
    pos = torch.as_tensor(positions).long()
    return int(ring_origin) + (int(ring_slot) * int(users_per_row) + int(u)) * int(ring_rows) + pos % int(ring_rows)


def entry_pool_rows(page_table_row, src: int, entries) -> torch.Tensor:
    """Logical entries of kv source ``src`` -> physical pool rows via the user's page table (kv_paged.py:231-236). Asserts every
    page is allocated (a -1 page would silently read another row)."""
    pt = torch.as_tensor(page_table_row).long()
    ent = torch.as_tensor(entries).long()
    per_page = PAGE_TOKENS // SRC_RATIO[src]
    pidx = ent // per_page
    if pidx.numel() == 0:
        return torch.zeros(0, dtype=torch.long)
    assert int(pidx.max()) < int(pt.numel()), f"source {src}: entry needs page {int(pidx.max())} > table {pt.numel()}"
    page = pt[pidx]
    assert bool(
        (page >= 0).all()
    ), f"source {src}: unallocated page in the user's page table (released or never admitted?)"
    return page * PAGE_ROWS + SRC_OFF[src] + ent % per_page


def cs_deinterleave(per_col, n_entries: int) -> torch.Tensor:
    """Column-sharded key slab -> entries in order. per_col[c] = [n_local, D] rows of mesh column c (entry e = local * cols + c)."""
    cols = len(per_col)
    if n_entries <= 0:
        return torch.zeros(0, int(per_col[0].shape[-1]) if per_col else IDX_DIM, dtype=torch.bfloat16)
    nl = min(int(t.shape[0]) for t in per_col)
    assert nl * cols >= n_entries, (nl, cols, n_entries)
    st = torch.stack([t[:nl] for t in per_col], dim=1)  # [nl, cols, D]
    return st.reshape(nl * cols, -1)[:n_entries]


def merge_intervals(pieces):
    """[[a, b), ...] -> sorted disjoint union."""
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in pieces if int(b) > int(a)):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


# ---- readers -------------------------------------------------------------------------------------------------------------------
class LiveReader:
    """Device reads in their server process (imports their modules lazily: nothing here runs at import time)."""

    def __init__(self, m):
        import ttnn
        from models.demos.blackhole.deepseek_v41_flash.tt import prefix_cache as PC

        self.ttnn, self.PC, self.m = ttnn, PC, m

    def pool_rows(self, r: int, phys: torch.Tensor) -> torch.Tensor:
        """physical rows of mesh row r -> bf16 [k, 512] (their gather_pool_rows: 16384-row pieces, fp8 converted exactly)."""
        if int(phys.numel()) == 0:
            return torch.zeros(0, HEAD_DIM, dtype=torch.bfloat16)
        assert int(phys.min()) >= 0 and int(phys.max()) < int(self.m.pool.total_rows), "pool row out of range"
        return self.PC.gather_pool_rows(self.m, int(r), phys.long()).to(torch.bfloat16)

    def key_slab(self, src: int, r: int, c: int, u: int, n_rows: int) -> torch.Tensor:
        """rows [0, n_rows) of user u of the decode key slab of owner ``src`` on device (r, c) -> bf16 [n_rows, 128]."""
        return self.key_slab_cols(src, r, [c], u, n_rows)[0]

    def key_slab_cols(self, src: int, r: int, cols, u: int, n_rows: int, row0: int = 0) -> list:
        """``key_slab`` for several columns of mesh row r with ONE device slice: rows [0, ceil32(n_rows)) of user u are sliced on
        device first (12-02: reading the whole [U, 1, n_local, 128] per-device slab, 32 times per hand-off, took ~7 s at 1.5k tokens).
        """
        ttnn = self.ttnn
        dec = self.m.index_owner[src]
        k = dec.k_cache
        n_local = int(k.shape[2])
        assert n_rows <= n_local, (n_rows, tuple(k.shape))
        a = (int(row0) // 32) * 32  # tile-aligned start; the rows before row0 are dropped on the host
        pad = min(n_local, -(-int(n_rows) // 32) * 32)
        sl = ttnn.slice(k, [int(u), 0, a, 0], [int(u) + 1, 1, pad, IDX_DIM])
        try:
            devs = ttnn.get_device_tensors(sl)
            out = []
            for c in cols:
                t = ttnn.to_torch(devs[device_index(r, c, self.m.cols)])
                assert t.dim() == 4 and int(t.shape[-1]) == IDX_DIM, tuple(t.shape)
                out.append(t[0, 0, int(row0) - a : int(n_rows) - a].to(torch.bfloat16).clone())
            return out
        finally:
            ttnn.deallocate(sl)


# ---- user lookup ---------------------------------------------------------------------------------------------------------------
def _model(M):
    return getattr(M, "m", M)


def resolve_user(M, user_or_row_slot=None, *, logical=None) -> int:
    """-> global model user p. ``int``: p itself; ``(mesh_row, u)``: mesh_row * U + u; ``logical=k``: the vLLM plugin's state slot k
    (``M.slots.phys[k]``, vllm_state.py:93-104 -- the slot ``release_request`` / ``prefill_forward(empty_slots)`` speak of).
    """
    m = _model(M)
    U = int(m.U)
    if logical is not None:
        return int(M.slots.phys[int(logical)])
    if isinstance(user_or_row_slot, (tuple, list)):
        r, u = (int(v) for v in user_or_row_slot)
        assert 0 <= u < U and 0 <= r < int(m.rows), (r, u)
        return r * U + u
    p = int(user_or_row_slot)
    assert 0 <= p < int(m.rows) * U, p
    return p


def find_user(M, prompt_ids) -> int | None:
    """Model user whose token history (``M.book``: prompt + fed tokens, vllm_state.py:268-293) starts with ``prompt_ids``; None if none.
    Only LIVE users (``M.slots.live``) -- a released user's book is cleared."""
    ids = torch.as_tensor(prompt_ids).long().reshape(-1)
    for p in sorted(M.slots.live):
        ctx = M.book.context(p)
        if ctx.numel() >= ids.numel() and torch.equal(ctx[: ids.numel()], ids):
            return int(p)
    return None


# ---- the state of one user -----------------------------------------------------------------------------------------------------
def _key_rows(m, reader, src: int, r: int, u: int, ne: int, e0: int = 0) -> torch.Tensor:
    """index keys [e0, ne) of user u (e0 a multiple of the mesh columns: the column-strided slab keeps entry e on column e % cols)."""
    dec = m.index_owner[src]
    cols = int(m.cols)
    if (
        ne - e0 <= 0
    ):  # 12-02: a hand-off whose rows all came from the runner's host store asks only for the windows (lo == E)
        return torch.zeros(0, IDX_DIM, dtype=torch.bfloat16)
    if getattr(dec, "cs", False):
        need = -(-ne // cols)
        assert need <= int(dec.n_alloc), f"layer {src}: {ne} entries need {need} local rows > slab {dec.n_alloc}"
        if hasattr(reader, "key_slab_cols"):
            assert e0 % cols == 0, (e0, cols)
            return cs_deinterleave(reader.key_slab_cols(src, r, list(range(cols)), u, need, row0=e0 // cols), ne - e0)
        return cs_deinterleave([reader.key_slab(src, r, c, u, need) for c in range(cols)], ne)
    assert ne <= int(dec.n_alloc), (src, ne, dec.n_alloc)
    return reader.key_slab(src, r, 0, u, ne)


def _stats(x: torch.Tensor) -> dict:
    if x.numel() == 0:
        return {"rows": 0, "nonfinite_rows": 0, "zero_rows": 0}
    f = x.float()
    return {
        "rows": int(x.shape[-2]),
        "nonfinite_rows": int((~torch.isfinite(f)).any(-1).sum()),
        "zero_rows": int((f == 0).all(-1).sum()),
    }


def user_state(
    M,
    user_or_row_slot=None,
    n_tokens: int | None = None,
    *,
    logical: int | None = None,
    reader=None,
    flush_keys: bool = True,
    keep: int = WIN_KEEP,
    pieces=None,
    ent_from: int = 0,
) -> dict:
    """Host copy of model user's KV state for positions [0, n_tokens).

    -> {"window": bf16 [40, n - lo, 512] (positions lo .. n-1 of every layer in ``layers`` order, lo = n - min(keep, R)),
        "latent": {src: bf16 [n // r_src, 512]}, "index_k": {src: bf16 [n // r_src, 128]}, "tokens": long [n] or None,
        "n", "win_lo", "layers", "pieces" (computed position intervals, see install_capture; None = unknown), "meta", "checks"}

    ``n_tokens`` default: ``M.book.n[p]`` (tokens whose KV the model holds). Read it BEFORE the user is released.
    """
    m = _model(M)
    pool = m.pool
    U, rows, cols = int(m.U), int(m.rows), int(m.cols)
    assert int(pool.T) == U, (pool.T, U)
    p = resolve_user(M, user_or_row_slot, logical=logical)
    r, u = divmod(p, U)
    book = getattr(M, "book", None)
    slots = getattr(M, "slots", None)
    if slots is not None:
        assert p in slots.live, f"user {p} is not live: its pages / book are gone (read before release_request)"
    if n_tokens is None:
        assert book is not None, "pass n_tokens when M is the bare Model"
        n_tokens = int(book.n[p])
    n = int(n_tokens)
    assert n > 0, n
    tokens = None
    if book is not None:
        assert int(book.n[p]) >= n, f"book holds {int(book.n[p])} tokens < n_tokens {n}"
        tokens = book.context(p)[:n].clone()
    reader = reader if reader is not None else LiveReader(m)
    t0 = time.perf_counter()

    # windows: the ring rows of the last min(keep, R) positions of every layer
    R = int(pool.ring_rows)
    lo = max(0, n - min(int(keep), R))
    pos = torch.arange(lo, n)
    layers = [int(L) for L in m.layer_ids]
    ids = [ring_pool_rows(int(pool.ring_origin), int(m.attns[L].ring_slot), U, u, R, pos) for L in layers]
    win = reader.pool_rows(r, torch.cat(ids)).reshape(len(layers), n - lo, HEAD_DIM)

    # compressed latents of the kv sources through the page table
    pt = pool.table_host()[p].long()
    latent = {}
    for src in SOURCES:
        ne = n // SRC_RATIO[src]
        ent = torch.arange(int(ent_from) // SRC_RATIO[src], ne)  # 12-02: only the rows the hand-off needs
        phys = entry_pool_rows(pt, src, ent)
        if ne and hasattr(
            pool, "phys_rows"
        ):  # cross-check against THEIR translation on a sample (paged_ops.py:149-154)
            k = min(ne, 4096)
            assert torch.equal(
                phys[:k], pool.phys_rows(p, src, ent[:k]).long()
            ), f"page translation differs (source {src})"
        latent[src] = reader.pool_rows(r, phys)
        assert tuple(latent[src].shape) == (int(ent.numel()), HEAD_DIM), (src, tuple(latent[src].shape))

    # index keys from the decode slab (pending lazy export flushed first: dsv41_model.py:1701)
    if flush_keys and hasattr(m, "flush_key_exports"):
        m.flush_key_exports([p], why="ssport extract")
    index_k = {}
    for src in SOURCES:
        ne = n // SRC_RATIO[src]
        e0 = int(ent_from) // SRC_RATIO[src]
        index_k[src] = _key_rows(m, reader, src, r, u, ne, e0)
        assert tuple(index_k[src].shape) == (ne - e0, IDX_DIM), (src, tuple(index_k[src].shape))

    pages = [int(x) for x in pt.tolist() if int(x) >= 0]
    meta = dict(
        user=p,
        mesh_row=r,
        in_row=u,
        users_per_row=U,
        mesh=(rows, cols),
        read_device=device_index(r, 0, cols),
        pool_dtype=str(getattr(pool, "dtype", "?")),
        ring_rows=R,
        ring_origin=int(pool.ring_origin),
        ring_slots={L: int(m.attns[L].ring_slot) for L in layers},
        pages=pages,
        key_slab_colsharded={src: bool(getattr(m.index_owner[src], "cs", False)) for src in SOURCES},
        seconds=round(time.perf_counter() - t0, 3),
    )
    checks = {"window": _stats(win), "latent": {s: _stats(v) for s, v in latent.items()}}
    checks["index_k"] = {s: _stats(v) for s, v in index_k.items()}
    checks["pages_needed"] = -(-n // PAGE_TOKENS)
    checks["pages_held"] = len(pages)
    return dict(
        window=win,
        win_lo=lo,
        layers=layers,
        latent=latent,
        index_k=index_k,
        tokens=tokens,
        n=n,
        pieces=None if pieces is None else [list(x) for x in pieces],
        meta=meta,
        checks=checks,
    )


# ---- capture at release ---------------------------------------------------------------------------------------------------------
def install_capture(M, store: dict | None = None, predicate=None, min_tokens: int = 256, log=print):
    """Wrap (on the instances, nothing on disk changes):

    * ``M.release_request(slot)``: before the original, if model user p = ``M.slots.phys[slot]`` is live and holds >= ``min_tokens``
      tokens (and ``predicate(p, tokens)``), ``store[(p, n, hash(tokens))] = user_state(M, p, n)``;
    * ``M.m.prefill_interleaved(items, chunk, ...)``: logs the computed interval [start, end) of every (user, start, end) item; a
      start-0 item (a new prompt, dsv41_model.py:2250-2260) resets the user's log;
    * ``M.m._apc_restore_wave``: a host-tier prefix-cache restore moves the start of the logged piece to the snapshot position
      (dsv41_model.py:1849-1880); a device-tier (APC_PAGED) hit already arrives as start = hit_tokens (dsv41_model.py:2247-2248).

    The log lets ``repack`` check that the window rows it needs were written by THIS request (the sink writes ring rows only for
    computed chunks; a prefix hit replays only the last >= 128 positions, prefix_cache.py:16-17)."""
    store = CAPTURED if store is None else store
    m = _model(M)
    if getattr(M, "_ssport_capture", None) is not None:
        log("ssport capture already installed")
        return store
    pieces: dict = {}
    orig_release = M.release_request
    orig_pi = m.prefill_interleaved
    orig_rw = getattr(m, "_apc_restore_wave", None)

    def release_request(slot, *a, **k):
        p = None
        try:
            p = int(M.slots.phys[int(slot)])
            if p in M.slots.live:
                n = int(M.book.n[p])
                toks = M.book.context(p)
                if n >= min_tokens and (predicate is None or predicate(p, toks)):
                    M._resolve_tail()
                    pc = list(pieces.get(p, []))
                    if pc:
                        pc.append([max(e for _, e in pc), n])  # decode-computed positions
                    st = user_state(M, p, n, pieces=pc or None)
                    key = (p, n, hash(tuple(toks.tolist())))
                    store[key] = st
                    log(f"ssport: captured user {p} ({n} tokens) in {st['meta']['seconds']} s -> key {key}")
        except Exception as ex:  # noqa: BLE001 -- never break the server's release
            store.setdefault("_errors", []).append((p, repr(ex)))
            log(f"ssport: capture of user {p} failed: {ex!r}")
        finally:
            if p is not None:
                pieces.pop(p, None)
        return orig_release(slot, *a, **k)

    def prefill_interleaved(items, chunk, *a, **k):
        for b, _t, st, e in items:
            if int(st) == 0:
                pieces[int(b)] = []
            pieces.setdefault(int(b), []).append([int(st), int(e)])
        return orig_pi(items, chunk, *a, **k)

    def apc_restore_wave(wave, *a, **k):
        out = orig_rw(wave, *a, **k)
        for (b, _t, st0, e), (_b2, _t2, st1, _e2) in zip(wave, out):
            lst = pieces.get(int(b))
            if int(st1) != int(st0) and lst and lst[-1][1] == int(e):
                lst[-1][0] = int(st1)
        return out

    M.release_request = release_request
    m.prefill_interleaved = prefill_interleaved
    if orig_rw is not None:
        m._apc_restore_wave = apc_restore_wave
    M._ssport_capture = dict(store=store, pieces=pieces, orig=(orig_release, orig_pi, orig_rw))
    log("ssport capture installed (release_request / prefill_interleaved / _apc_restore_wave wrapped)")
    return store


def uninstall_capture(M):
    cap = getattr(M, "_ssport_capture", None)
    if cap is None:
        return
    orig_release, orig_pi, orig_rw = cap["orig"]
    m = _model(M)
    for obj, name in ((M, "release_request"), (m, "prefill_interleaved"), (m, "_apc_restore_wave")):
        obj.__dict__.pop(name, None)  # drop the instance override: the class method is back
    M._ssport_capture = None


def save_state(state: dict, path: str) -> None:
    torch.save(state, path)


# Control-port recipe (ssx.py, the server idle):
#   import sys; sys.path.insert(0, "/ssport")              # wherever this directory is mounted in the container
#   import extract as X; X.install_capture(M)             # once
#   ... send the hand-off request(s) with max_tokens=1 ...
#   [ (k, v["meta"]["seconds"]) for k, v in X.CAPTURED.items() if k != "_errors" ]
#   X.save_state(X.CAPTURED[key], "/ssport/out/user.pt")
