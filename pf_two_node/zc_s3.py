"""P_ZC S3: the decode-side state D needs when it runs NO tail (pf2X's answers, state/pf2X_answers_to_pfrate_zc.md), captured on P during the request's LAST chunk:
  taps    : MEAN over the 4 mHC streams at the INPUT of layers 37, 38, 39 for positions [n-128, n) (tt/prefill_taps.py on D), bf16 -> D's stash layout [3, 128 slots, 10, 512];
  head in : the final layer output at position n-1: x = the 4 streams [4, 5120] and pres = the head pre-mix weights [4] (D: head.forward(x, pres) on dyn_out's row), fp32;
  prev_cs : [kv | gate] projection of the LAST prompt token at the compressor input, fp32 [1024], ratio-2 owners L2, L8, L14 (D decode: attn.prev_cs).
P layouts (branch tree e9d1913, code read): OWN_ROWS boundary tensors (DevH.streams [.., S/(SP TP), 4H], DevH.pre [.., S/(SP TP), >=4]) hold row block r*TP + c on chip (r, c)
(tt/layout.own_rows_to_host); the compressor's p = [kv | gate] [.., S/SP, 1024] is row-split over the mesh rows (positions start + r * S/SP + i) and TP-replicated
(tt/compressor.TtCompressor.__call__ -> _pool(p)).
v2 records (proposal to pf2X; same 24-byte sub-header): 9 TAPS (layer 37/38/39, pos n, n_rec 1280 = 128 slots x 10 rows, rec_bytes 1024 bf16), 10 HEADIN (layer 0, pos n-1, n_rec 1,
rec_bytes 4*5120*4 + 4*4: x fp32 then pres fp32), 11 PREVCS (layer 2/8/14, pos n-1, n_rec 1, rec_bytes 4096 fp32)."""
import os

import numpy as np


def _os_env(k):
    return os.environ.get(k)

CFG_TAPS, CFG_HEADIN, CFG_PREVCS = 9, 10, 11
TAP_LAYERS = (37, 38, 39)
PREVCS_LAYERS = (2, 8, 14)
HIDDEN = 5120
HC = 4
TAP_ROWS = 128
PIECE = 512


# ---- host packers (CPU-tested) -----------------------------------------------------------------------------------------------------------------------------
def taps_slots(tap_rows_by_layer, n, tap_layers=TAP_LAYERS, tap_rows=TAP_ROWS):
    """{layer: float/bf16 [128, 5120] = positions n-128 .. n-1 in POSITION order (mean over streams already taken)} -> uint16 bf16 bits [3, 128, 10, 512] in SLOT order
    (slot = position % 128), the layout D scatters into its stash (row li * S10 + 10 * (ud * 128 + slot) + c). Positions < 0 (n < 128) stay zero."""
    import torch

    out = torch.zeros(len(tap_layers), tap_rows, HIDDEN // PIECE, PIECE, dtype=torch.bfloat16)
    for li, L in enumerate(tap_layers):
        rows = torch.as_tensor(tap_rows_by_layer[L]).to(torch.bfloat16).reshape(tap_rows, HIDDEN)
        for i in range(tap_rows):
            p = n - tap_rows + i
            if p >= 0:
                out[li, p % tap_rows] = rows[i].reshape(HIDDEN // PIECE, PIECE)
    return out.view(torch.int16).numpy().view(np.uint16)


def headin_bytes(x_streams, pres):
    """x [4, 5120] + pres [>=4] -> fp32 bytes (x then the first 4 pres)"""
    x = np.asarray(x_streams, dtype=np.float32).reshape(HC, HIDDEN)
    p = np.asarray(pres, dtype=np.float32).reshape(-1)[:HC]
    return x.tobytes() + p.tobytes()


def s3_records(n, taps_u16, headin, prevcs, seq0=0, tap_layers=TAP_LAYERS):
    """-> list of v2 record payloads (zc_emit.rec format) for TAPS / HEADIN / PREVCS"""
    from .zc_emit import rec

    out, seq = [], seq0
    for li, L in enumerate(tap_layers):
        body = np.ascontiguousarray(taps_u16[li]).tobytes()
        out.append(rec(CFG_TAPS, L, n, taps_u16.shape[1] * (HIDDEN // PIECE), 2 * PIECE, seq, body))
        seq += 1
    if headin is not None:
        out.append(rec(CFG_HEADIN, 0, n - 1, 1, len(headin), seq, headin))
        seq += 1
    for L in PREVCS_LAYERS:
        if L in prevcs:
            b = np.asarray(prevcs[L], dtype=np.float32).reshape(-1).tobytes()
            assert len(b) == 4096, (L, len(b))
            out.append(rec(CFG_PREVCS, L, n - 1, 1, 4096, seq, b))
            seq += 1
    return out


# ---- device-side capture (runs on P; verified on the device against model.to_host) ------------------------------------------------------------------------
def own_rows(t, positions, start, sp, tp, rows_total):
    """rows at absolute ``positions`` (chunk starting at ``start``, ``rows_total`` rows) of a boundary tensor, by its per-chip row count: OWN_ROWS (rows_total / (SP TP) a chip,
    row block r*TP + c on chip (r, c)) or row-split + TP-replicated (rows_total / SP a chip, mesh row r, column 0 read) -> torch [k, W] (one read per chip touched)."""
    import torch
    import ttnn

    devs = ttnn.get_device_tensors(t)
    per = int(devs[0].shape[-2])
    if per * sp * tp == rows_total:
        chip_of = lambda q: q  # noqa: E731
    elif per * sp == rows_total:
        chip_of = lambda q: q * tp  # noqa: E731
    else:
        raise ValueError(f"boundary tensor with {per} rows a chip for a {rows_total}-row chunk on {sp}x{tp}")
    by_chip, out = {}, {}
    for p in positions:
        q, i = divmod(p - start, per)
        by_chip.setdefault(q, []).append((p, i))
    for q, lst in by_chip.items():
        a = ttnn.to_torch(devs[chip_of(q)]).float()
        a = a.reshape(-1, a.shape[-1])
        for p, i in lst:
            out[p] = a[i]
    return torch.stack([out[p] for p in positions])


PROF = {}  # pfrate 12-01 (P_ZC_S3_PROF=1): host time of the armed hooks, per request (reset at arm(keep=False)); reported in REQ_END "s3_prof"


def _prof_on():
    import os as _os

    return _os.environ.get("P_ZC_S3_PROF", "0") == "1"


def _padd(k, dt, n=1):
    PROF[k + "_ms"] = PROF.get(k + "_ms", 0.0) + dt * 1e3
    PROF[k + "_n"] = PROF.get(k + "_n", 0) + n


def _gdt(t):
    """ttnn.get_device_tensors, timed under P_ZC_S3_PROF (the hypothesis: these host calls on the 32-chip mesh are the S3 hooks' ~36 ms in the forward)"""
    import time as _t

    import ttnn

    t0 = _t.perf_counter()
    d = ttnn.get_device_tensors(t)
    if _prof_on():
        _padd("gdt", _t.perf_counter() - t0)
    return d


def _copy_on():
    import os as _os

    return _os.environ.get("P_ZC_S3_COPY", "1") != "0"


def _nogdt():
    import os as _os

    return _os.environ.get("P_ZC_S3_NOGDT", "0") == "1"


def _chip_map(t, start, sp, tp, rows_total):
    import ttnn

    if _nogdt():  # (fix candidate: the mesh tensor's shape is the per-chip shape -> no per-chip tensor list in the forward)
        per = int(t.shape[-2])
    else:
        devs = _gdt(t)
        per = int(devs[0].shape[-2])
        if _prof_on():  # (the fix's precondition, checked on the device: t.shape == per-chip shape)
            PROF["shape_eq"] = PROF.get("shape_eq", True) and list(t.shape) == list(devs[0].shape)
    if per * sp * tp == rows_total:
        return per, (lambda q: q)
    if per * sp == rows_total:
        return per, (lambda q: q * tp)
    raise ValueError(f"boundary tensor with {per} rows a chip for a {rows_total}-row chunk on {sp}x{tp}")


def slice_copy(t, positions, start, sp, tp, rows_total):
    """P_ZC_S3_SLICE (pfrate 12-01): device copies of only the 32-aligned local row ranges that hold ``positions`` (one ttnn.slice per distinct range; a slice
    runs on every chip, the read takes the owning chip) instead of a clone of the whole chunk tensor -> {"per", "parts": [(tensor, lo, [(p, chip, i)])]}.
    own_rows_sliced() reads them: the rows are the same bytes as own_rows() of the full tensor, the host read is ~rows/per of it."""
    import ttnn

    import time as _t

    per, chip_of = _chip_map(t, start, sp, tp, rows_total)
    shape = list(t.shape) if _nogdt() else list(_gdt(t)[0].shape)
    rng = {}
    for p in positions:
        q, i = divmod(p - start, per)
        rng.setdefault(q, []).append((p, chip_of(q), i))
    by_range = {}
    for q, lst in rng.items():
        lo = min(i for _p, _c, i in lst) // 32 * 32
        hi = min(per, -(-(max(i for _p, _c, i in lst) + 1) // 32) * 32)
        by_range.setdefault((lo, hi), []).extend(lst)
    parts = []
    for (lo, hi), lst in sorted(by_range.items()):
        b, e = [0] * len(shape), list(shape)
        b[-2], e[-2] = lo, hi
        t0 = _t.perf_counter()
        if (lo, hi) == (0, per):  # (.45 12-01 [M]: a full-range ttnn.slice gave a tensor without the per-chip list (IndexError on read, rid 9003): copy whole)
            parts.append((ttnn.clone(t, memory_config=ttnn.DRAM_MEMORY_CONFIG), 0, lst))
        else:
            parts.append((ttnn.slice(t, b, e, memory_config=ttnn.DRAM_MEMORY_CONFIG), lo, lst))
        if _prof_on():
            _padd("copy", _t.perf_counter() - t0)
    return {"per": per, "parts": parts}


def own_rows_sliced(sc, positions):
    """rows at ``positions`` from slice_copy()'s parts (one read per (part, chip)); frees the parts"""
    import torch
    import ttnn

    out = {}
    for tt_, lo, lst in sc["parts"]:
        devs = ttnn.get_device_tensors(tt_)
        by_chip = {}
        for p, c, i in lst:
            by_chip.setdefault(c, []).append((p, i))
        for c, pl in by_chip.items():
            if c >= len(devs):
                raise IndexError(f"S3 slice part: chip {c} of {len(devs)} device tensors (shape {tuple(tt_.shape)}, lo {lo}, rows {len(pl)})")
            a = ttnn.to_torch(devs[c]).float()
            a = a.reshape(-1, a.shape[-1])
            for p, i in pl:
                out[p] = a[i - lo]
        ttnn.deallocate(tt_)
    return torch.stack([out[p] for p in positions])


def _read(c, positions, start, sp, tp, rows_total):
    """a pending copy -> rows (a slice_copy dict or a whole-tensor clone)"""
    if isinstance(c, dict):
        return own_rows_sliced(c, positions)
    out = own_rows(c, positions, start, sp, tp, rows_total)
    _ttnn().deallocate(c)
    return out


def _slice():
    import os as _os

    return _os.environ.get("P_ZC_S3_SLICE", "0") == "1"


def row_split_row(t, p, start, sp, tp, rows_total):
    """one row of a row-split, TP-replicated tensor ([.., S/SP, W] on mesh row r = positions start + r*S/SP + i): read mesh column 0 of the owning row."""
    import ttnn

    per = rows_total // sp
    r, i = divmod(p - start, per)
    a = ttnn.to_torch(ttnn.get_device_tensors(t)[r * tp]).float()
    return a.reshape(-1, a.shape[-1])[i]


def _defer():
    import os as _os

    return _os.environ.get("P_ZC_S3_DEFER", "1") in ("1", "late")


def _ttnn():
    import ttnn

    return ttnn


class S3Capture:
    """Installed once (P_ZC); ``arm(n, start, rows)`` before the request's last chunk, ``take()`` after it. Wraps model.layer (inputs of 37-39, the final output) and
    TtCompressor._pool (p of L2/8/14) while armed. The reads inside the forward block on the device once per captured tensor (only in the armed chunk)."""

    def __init__(self, runtime, last_layer=39):
        from models.demos.deepseek_v41_flash_d_p.tt import compressor as CMP

        self.rt, self.m, self.CMP = runtime, runtime.model, CMP
        self.sp, self.tp = tuple(self.m.mesh.shape)
        self.last_layer = last_layer
        self.armed = None
        self.cur_layer = None
        self.res = {}
        self.check, self.verified, self.prev_verified = {}, 0, 0
        self._inner = 0.0
        self.pending = []  # pfrate 12-01 (P_ZC_S3_DEFER): device copies taken inside the forward, read in take() after the chunk (no host sync mid-forward)
        orig_layer = self.m.layer
        orig_pool = CMP.TtCompressor._pool
        cap = self

        def full(t):  # P_ZC_S3_VERIFY: the whole boundary tensor through the model's own host path (to check the row extraction)
            import os as _os

            return _os.environ.get("P_ZC_S3_VERIFY") == "1" and cap.verified < 1

        def layer(i, h, start, st, end=None):
            if cap.armed is None:
                return orig_layer(i, h, start, st, end=end)
            import time as _t

            t_in = _t.perf_counter()
            r_ = _layer_armed(i, h, start, st, end)
            if _prof_on():
                _padd("hook_layer", _t.perf_counter() - t_in - cap._inner)
                _padd("model_layer", cap._inner)
            return r_

        def _layer_armed(i, h, start, st, end):
            import time as _t

            cap._inner = 0.0
            n, s0, rows = cap.armed
            cap.cur_layer = i
            if _os_env("P_ZC_LAYER_DUMP") and hasattr(h, "streams") and s0 <= n - 1 < s0 + rows and _defer():  # (pfrate 12-01 accuracy: every layer's INPUT streams at n-1, for the per-layer P-vs-D compare)
                cap.pending.append(("lay", i, slice_copy(h.streams, [n - 1], s0, cap.sp, cap.tp, rows), n, s0, rows))
            if i in TAP_LAYERS and hasattr(h, "streams"):
                pos = [p for p in range(n - TAP_ROWS, n) if s0 <= p < s0 + rows]  # (pfrate 11-30: the window positions inside THIS chunk; the rest come from an earlier chunk / the slot's previous request, merge_taps)
                if pos and _defer() and not full(h):  # (a device copy now, the host read after the chunk: the forward never waits for the host)
                    if _copy_on():
                        cap.pending.append(("tap", i, slice_copy(h.streams, pos, s0, cap.sp, cap.tp, rows) if _slice() else _ttnn().clone(h.streams, memory_config=_ttnn().DRAM_MEMORY_CONFIG), pos, s0, rows))
                elif pos:
                    x = own_rows(h.streams, pos, s0, cap.sp, cap.tp, rows)  # [len(pos), 4H]
                    xm = x.reshape(len(pos), HC, HIDDEN).mean(dim=1)
                    cap.res.setdefault("tap_parts", {}).setdefault(i, []).append((pos, xm))
                if len(pos) == TAP_ROWS and not (_defer() and not full(h)):
                    cap.res.setdefault("taps", {})[i] = xm
                    if full(h):
                        ref = cap.m.to_host(h).float()[pos[0] - s0 : pos[-1] - s0 + 1, : HC * HIDDEN]
                        cap.check[f"taps_L{i}"] = float((ref - x).abs().max())
            t_o = _t.perf_counter()
            out = orig_layer(i, h, start, st, end=end)
            cap._inner = _t.perf_counter() - t_o  # (the model's layer incl. its pool calls: excluded from hook_layer; the pool hook is timed on its own)
            if i == cap.last_layer and hasattr(out, "streams") and s0 <= n - 1 < s0 + rows and _defer() and not full(out) and not _copy_on():
                pass
            elif i == cap.last_layer and hasattr(out, "streams") and s0 <= n - 1 < s0 + rows and _defer() and not full(out):
                tt_ = _ttnn()
                if _slice():
                    cap.pending.append(("head", slice_copy(out.streams, [n - 1], s0, cap.sp, cap.tp, rows), slice_copy(out.pre, [n - 1], s0, cap.sp, cap.tp, rows), n, s0, rows))
                else:
                    cap.pending.append(("head", tt_.clone(out.streams, memory_config=tt_.DRAM_MEMORY_CONFIG), tt_.clone(out.pre, memory_config=tt_.DRAM_MEMORY_CONFIG), n, s0, rows))
            elif i == cap.last_layer and hasattr(out, "streams") and s0 <= n - 1 < s0 + rows:
                x = own_rows(out.streams, [n - 1], s0, cap.sp, cap.tp, rows)[0].reshape(HC, HIDDEN)
                p = own_rows(out.pre, [n - 1], s0, cap.sp, cap.tp, rows)[0][:HC]
                cap.res["headin"] = (x, p)
                if full(out):
                    ref = cap.m.to_host(out).float()[n - 1 - s0]
                    cap.check["head_x"] = float((ref[: HC * HIDDEN] - x.reshape(-1)).abs().max())
                    cap.check["head_pre"] = float((ref[HC * HIDDEN : HC * HIDDEN + HC] - p).abs().max())
                    cap.verified += 1
                    print(f"PQ ZC S3 VERIFY (row extraction vs model.to_host, max abs diff, 0 = same rows): {cap.check}", flush=True)
            cap.cur_layer = None
            return out

        def pool(self_c, p):
            if cap.armed is not None and _defer() and not _copy_on():
                return orig_pool(self_c, p)
            if cap.armed is not None and cap.cur_layer in PREVCS_LAYERS and cap.armed[1] <= cap.armed[0] - 1 < cap.armed[1] + cap.armed[2] and _defer() and _slice() and _prof_on():
                import time as _t

                t_p = _t.perf_counter()
                c_ = slice_copy(p, [cap.armed[0] - 1], cap.armed[1], cap.sp, cap.tp, cap.armed[2])
                cap.pending.append(("prev", cap.cur_layer, c_, cap.armed[0], cap.armed[1], cap.armed[2]))
                _padd("hook_pool", _t.perf_counter() - t_p)
                return orig_pool(self_c, p)
            if cap.armed is not None and cap.cur_layer in PREVCS_LAYERS and cap.armed[1] <= cap.armed[0] - 1 < cap.armed[1] + cap.armed[2]:
                n, s0, rows = cap.armed
                if _defer() and not full(p) and not (_os_env("P_ZC_S3_VERIFY") == "1" and cap.prev_verified < len(PREVCS_LAYERS)):
                    tt_ = _ttnn()
                    cap.pending.append(("prev", cap.cur_layer, slice_copy(p, [n - 1], s0, cap.sp, cap.tp, rows) if _slice() else tt_.clone(p, memory_config=tt_.DRAM_MEMORY_CONFIG), n, s0, rows))
                    return orig_pool(self_c, p)
                cap.res.setdefault("prevcs", {})[cap.cur_layer] = own_rows(p, [n - 1], s0, cap.sp, cap.tp, rows)[0][:1024]
                if full(p) or (_os_env("P_ZC_S3_VERIFY") == "1" and cap.prev_verified < len(PREVCS_LAYERS)):  # the model's own host path for row-split tensors (tt/layout.row_split_to_host)
                    from models.demos.deepseek_v41_flash_d_p.tt.layout import row_split_to_host

                    ref = row_split_to_host(cap.m.mesh, p).float()[n - 1 - s0][:1024]
                    cap.check[f"prev_cs_L{cap.cur_layer}"] = float((ref - cap.res["prevcs"][cap.cur_layer]).abs().max())
                    cap.prev_verified += 1
                    print(f"PQ ZC S3 VERIFY prev_cs L{cap.cur_layer} (vs row_split_to_host, max abs diff): {cap.check[f'prev_cs_L{cap.cur_layer}']}", flush=True)
            return orig_pool(self_c, p)

        import os as _os

        if _os.environ.get("P_ZC_S3_HOOK_LAYER", "1") == "1":  # (pfrate 12-01 A/B: install the layer wrapper / the pool patch separately)
            self.m.layer = layer
        elif _os.environ.get("P_ZC_S3_HOOK_LAYER") == "noop":  # (A/B: a do-nothing pass-through instance wrapper: is ANY wrapper of model.layer the ~30 ms?)

            def noop(i, h, start, st, end=None):
                return orig_layer(i, h, start, st, end=end)

            self.m.layer = noop
        if _os.environ.get("P_ZC_S3_HOOK_POOL", "1") == "1":
            CMP.TtCompressor._pool = pool

    def arm(self, n, start, rows, keep=False):
        """capture for a request ending at n in the chunk [start, start + rows); ``keep``: add to what earlier chunks of the same request captured (a split request)"""
        self.armed = (int(n), int(start), int(rows))
        if not keep:
            self.res = {}
            PROF.clear()
            if self.pending:  # (copies of a request that never reached take(), e.g. a failed one)
                for e in self.pending:
                    for x in [y for z in e[1:] for y in ([t_ for t_, _lo, _l in z["parts"]] if isinstance(z, dict) else [z])]:
                        if hasattr(x, "shape") and not isinstance(x, (list, tuple)):
                            try:
                                _ttnn().deallocate(x)
                            except Exception:  # noqa: BLE001
                                pass
                self.pending = []

    def take(self):
        """the captured S3 rows; deferred copies are read here (after the chunk: the device runs the copies in order, one wait at the end)"""
        if self.pending:
            for e in self.pending:
                if e[0] == "tap":
                    _, i, c, pos, s0, rows = e
                    xm = _read(c, pos, s0, self.sp, self.tp, rows).reshape(len(pos), HC, HIDDEN).mean(dim=1)
                    self.res.setdefault("tap_parts", {}).setdefault(i, []).append((pos, xm))
                    if len(pos) == TAP_ROWS:
                        self.res.setdefault("taps", {})[i] = xm
                elif e[0] == "head":
                    _, cs, cp, n, s0, rows = e
                    self.res["headin"] = (_read(cs, [n - 1], s0, self.sp, self.tp, rows)[0].reshape(HC, HIDDEN), _read(cp, [n - 1], s0, self.sp, self.tp, rows)[0][:HC])
                elif e[0] == "lay":
                    _, L, c, n, s0, rows = e
                    self.res.setdefault("layers", {})[L] = _read(c, [n - 1], s0, self.sp, self.tp, rows)[0].reshape(HC, HIDDEN)
                elif e[0] == "prev":
                    _, L, c, n, s0, rows = e
                    self.res.setdefault("prevcs", {})[L] = _read(c, [n - 1], s0, self.sp, self.tp, rows)[0][:1024]
            self.pending = []
        r, self.armed = self.res, None
        if _prof_on():
            r["prof"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in PROF.items()}
        return r


def merge_taps(res, n, prev=None, prev_below=0, tap_layers=TAP_LAYERS):
    """pfrate 11-30: the tap window [n - 128, n) of each tap layer (position order, [128, HIDDEN]) from the parts captured in this request's chunks (``res["tap_parts"]``)
    and, for positions below ``prev_below`` (the resident prefix this request continued from), the slot's previous window ``prev`` = (n_prev, {L: [128, HIDDEN] for
    positions [n_prev - 128, n_prev)}). Positions < 0 (n < 128) are zero. -> {L: tensor} or None when a needed position is in neither (no S3 then: D NACKs, never wrong taps)."""
    import torch

    parts = res.get("tap_parts", {})
    out = {}
    for L in tap_layers:
        w = torch.zeros(TAP_ROWS, HIDDEN, dtype=torch.float32)
        have = set()
        for pos, x in parts.get(L, []):
            for j, p in enumerate(pos):
                w[p - (n - TAP_ROWS)] = x[j].float()
                have.add(p)
        for p in range(max(0, n - TAP_ROWS), n):
            if p in have:
                continue
            if prev is not None and p < prev_below and prev[0] - TAP_ROWS <= p < prev[0] and L in prev[1]:
                w[p - (n - TAP_ROWS)] = torch.as_tensor(prev[1][L][p - (prev[0] - TAP_ROWS)]).float()
            else:
                return None
        out[L] = w
    return out
