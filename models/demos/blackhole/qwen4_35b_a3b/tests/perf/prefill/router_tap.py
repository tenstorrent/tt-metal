# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Router tap (DIAGNOSTIC, default OFF, logging only): is the deterministic last-token effect of the n = 704 pre-check a near-tied MoE top-8 flip?

``sp4_users.py --mode equal --tap-router`` installs the tap around the two passes it already runs and writes ``OUT/router_tap/<label>.pt``:

  decode oracle (eager, prefill by decode)  the MoE-block input ``block`` [32 lanes, 2048] of every layer at the LAST ``rows`` steps (positions n-3 .. n-1), read from
                                            device 0 (replicated); the router logits are recomputed on the host from it (fp32 accumulate, rounded to bf16) with the
                                            layer's own router weight.  No device op is added, nothing is changed: ``layer.dec.moe`` is wrapped, the original runs unchanged.
  SP4 prefill (per user)                    ``PrefillMoe.route`` is wrapped: the original runs unchanged, then ONE extra copy of its router matmul (same op, same config)
                                            gives the device logits of every valid row; the routing the device really used (``Routing.idx`` / ``scores``) is read for the last
                                            ``rows`` rows, the x rows too.  Margins (top-8 vs 9th, in bf16 ulps) of ALL valid rows come from the device logits.

Everything is read after the op, nothing is written to the device, no new op type (matmul + reads).  Analysis (CPU): ``python router_tap.py analyze <file.pt>``.
The host part (``router_stats`` / ``analyze``) has no ttnn import (CPU test: tests/test_router_tap_no_device.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

E, K, H = 256, 8, 2048  # experts, top-k, hidden (Qwen4-35B-A3B geometry)


# ------------------------------------------------------------------------------------------------ host part (pure torch)
def ulp_bf16(x: torch.Tensor) -> torch.Tensor:
    """Spacing of bf16 numbers at |x| (8 significant bits: 2 ** (floor(log2|x|) - 7))."""
    a = x.float().abs().clamp_min(2.0**-126)
    return torch.exp2(torch.floor(torch.log2(a)) - 7)


def host_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [R, H] bf16, w [E, H] bf16 (the router weight, HF layout) -> bf16 [R, E]: fp32 accumulate, one rounding (the device matmul accumulates in fp32 too)."""
    return (x.float() @ w.float().t()).to(torch.bfloat16)


def router_stats(logits: torch.Tensor) -> dict:
    """Per row of ``logits`` [R, E]: top-8 ids (descending), 9th id, margin top8 - 9th (logit units and bf16 ulps of the 8th logit), softmax weight of the 8th."""
    v, i = logits.float().topk(K + 1, dim=-1)
    m89 = v[:, K - 1] - v[:, K]
    return dict(
        top=i[:, :K].clone(),
        ninth=i[:, K].clone(),
        m89=m89,
        m89_ulp=m89 / ulp_bf16(v[:, K - 1]),
        p8=torch.softmax(v[:, :K], dim=-1)[:, K - 1],
    )


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def analyze(tap: dict, rel_x: float = 0.05) -> dict:
    """Per lane and last row r (global position n-3+r), per layer: SP4 device top-8 vs the decode (host-recomputed) top-8, margins, x / logit relative error.

    Returns ``dict(rows=[...], lanes={lane: {r: summary}}, base_rate=...)``; a summary has ``set_diff_layers`` (layers whose top-8 SETS differ), ``first_x_layer`` (first
    layer whose MoE input differs by more than ``rel_x``), ``flip_clean_input`` (a set difference at a layer whose MoE INPUT still agrees within ``rel_x``: a router flip
    on a clean input, not a consequence of an earlier error) and the margins at the differing layers.  ``host_vs_dev``: fraction of SP4 rows where the host-recomputed top-8 set differs from the device's (the host model's own error).
    """
    n, lanes, rows = tap["n"], tap["lanes"], tap["rows"]
    out = dict(n=n, rows=[n - rows + r for r in range(rows)], lanes={}, host_vs_dev=0.0, base_rate={})
    bad = tot = 0
    for lane in lanes:
        out["lanes"][lane] = {}
        for r in range(rows):
            per = []
            for L in sorted(tap["dec"]):
                s, d = tap["sp4"].get((lane, L)), tap["dec"][L]
                if s is None:
                    continue
                li = lanes.index(lane)
                dec_top = set(int(e) for e in d["stats"]["top"][r, li])
                sp_top = set(int(e) for e in s["idx_dev"][r])
                sp_host = set(int(e) for e in s["stats_host"]["top"][r])
                bad += sp_host != sp_top
                tot += 1
                per.append(
                    dict(
                        layer=L,
                        diff=dec_top != sp_top,
                        swapped=(sorted(sp_top - dec_top), sorted(dec_top - sp_top)),
                        m89_ulp_sp4=float(s["stats_dev"]["m89_ulp"][r]),
                        m89_ulp_dec=float(d["stats"]["m89_ulp"][r, li]),
                        p8_sp4=float(s["stats_dev"]["p8"][r]),
                        x_rel=_rel(s["x"][r], d["x"][r, li]),
                        logit_rel=_rel(s["logits_dev"][r], d["logits"][r, li]),
                    )
                )
            diff_layers = [p["layer"] for p in per if p["diff"]]
            first_x = next((p["layer"] for p in per if p["x_rel"] > rel_x), None)
            out["lanes"][lane][r] = dict(
                set_diff_layers=diff_layers,
                first_x_layer=first_x,
                flip_clean_input=any(p["diff"] and p["x_rel"] <= rel_x for p in per),
                diff_detail=[p for p in per if p["diff"]],
                x_rel_max=max((p["x_rel"] for p in per), default=0.0),
                x_rel_by_layer=[round(p["x_rel"], 4) for p in per],
            )
    out["host_vs_dev"] = bad / max(1, tot)
    for L in sorted(
        {k[1] for k in tap["sp4"]}
    ):  # base rate: share of valid rows per layer whose top-8 / 9th gap is below 1 and 4 bf16 ulps (device logits)
        m = torch.cat([tap["sp4"][(ln, L)]["m89_ulp_all"] for ln in lanes if (ln, L) in tap["sp4"]])
        out["base_rate"][L] = (float((m < 1).float().mean()), float((m < 4).float().mean()))
    return out


def report(res: dict) -> list[str]:
    """Short text report of ``analyze`` (<= ~30 lines)."""
    lines = [
        f"n={res['n']} last rows (positions) {res['rows']}; host-recomputed vs device top-8 set differ in {100 * res['host_vs_dev']:.2f} % of SP4 rows (host model error)"
    ]
    br = res["base_rate"]
    if br:
        ls = sorted(br)
        lines.append(
            "base rate over all valid rows: share with top8-9th gap < 1 ulp / < 4 ulp: mean "
            f"{100 * sum(br[L][0] for L in ls) / len(ls):.2f} % / {100 * sum(br[L][1] for L in ls) / len(ls):.2f} % per layer"
        )
    for lane, byr in res["lanes"].items():
        for r, s in byr.items():
            det = "; ".join(
                f"L{p['layer']} in{p['swapped'][0]} out{p['swapped'][1]} gap={p['m89_ulp_sp4']:.2f}/{p['m89_ulp_dec']:.2f}ulp p8={p['p8_sp4']:.3f}"
                for p in s["diff_detail"][:4]
            )
            lines.append(
                f"lane {lane} row {res['rows'][r]}: set-diff layers {s['set_diff_layers']} first x_rel>5% at L{s['first_x_layer']} "
                f"flip_clean_input={s['flip_clean_input']} x_rel_max={s['x_rel_max']:.3f}"
                + (f" | {det}" if det else "")
            )
    return lines


# ------------------------------------------------------------------------------------------------ device part (lazy ttnn)
class RouterTap:
    """Wraps (never replaces) ``layer.dec.moe`` (decode) and ``layer.pf.moe.route`` / ``layer.pf.routed`` (SP4) of every layer of ``model``.  ``phase``: 'dec' | 'sp4' | None."""

    def __init__(self, model, io, n: int, lanes, rows: int = 3):
        self.model, self.io, self.n, self.lanes, self.rows = model, io, n, list(lanes), rows
        self.phase: str | None = None
        self.dec: dict = {}  # layer -> dict(x [rows,lanes,H] bf16, logits [rows,lanes,E], stats, pos [rows])
        self.sp4: dict = {}  # (lane, layer) -> dict(...)
        self._undo: list = []
        self._ctx = None

    # ---- install / remove
    def install(self):
        for L, layer in enumerate(self.model.layers):
            self._wrap_dec(L, layer)
            self._wrap_sp4(L, layer)

    def remove(self):
        while self._undo:
            self._undo.pop()()

    def _router_w(self, layer) -> torch.Tensor:
        w = layer.dec.moe_shard.bw.router.to(torch.bfloat16)
        return w if tuple(w.shape) == (E, H) else w.t().contiguous()

    def _wrap_dec(self, L, layer):
        dec, orig, w = layer.dec, layer.dec.moe, self._router_w(layer)

        def moe(block, ctx):
            if self.phase == "dec" and ctx.pos >= self.n - self.rows:
                x = self.io.read(block, 0).reshape(-1, H)[self.lanes].to(torch.bfloat16)  # lane = tile row
                d = self.dec.setdefault(L, dict(x=[], logits=[], pos=[]))
                d["x"].append(x)
                d["logits"].append(host_logits(x, w))
                d["pos"].append(int(ctx.pos))
                if len(d["pos"]) == self.rows:
                    d["x"], d["logits"] = torch.stack(d["x"]), torch.stack(d["logits"])  # [rows, lanes, ...]
                    d["stats"] = {
                        k: v for k, v in zip(("top", "ninth", "m89", "m89_ulp", "p8"), self._stats3(d["logits"]))
                    }
            return orig(block, ctx)

        dec.moe = moe
        self._undo.append(lambda: dec.__dict__.pop("moe", None))

    @staticmethod
    def _stats3(logits):  # [rows, lanes, E] -> router_stats fields reshaped back to [rows, lanes, ...]
        r, ln, e = logits.shape
        s = router_stats(logits.reshape(r * ln, e))
        return [s[k].reshape(r, ln, *s[k].shape[1:]) for k in ("top", "ninth", "m89", "m89_ulp", "p8")]

    def _wrap_sp4(self, L, layer):
        pf = layer.pf
        moe, orig_route, orig_routed = pf.moe, pf.moe.route, pf.routed
        w = self._router_w(layer)

        def routed(x_full, ctx):
            self._ctx = ctx
            try:
                return orig_routed(x_full, ctx)
            finally:
                self._ctx = None

        def route(x):
            r = orig_route(x)
            if self.phase == "sp4" and self._ctx is not None:
                self._tap_sp4(L, moe, w, x, r, self._ctx)
            return r

        pf.routed, moe.route = routed, route
        self._undo.append(lambda: (pf.__dict__.pop("routed", None), moe.__dict__.pop("route", None)))

    def _tap_sp4(self, L, moe, w, x, r, ctx):
        import ttnn

        c = ctx
        n_real, lane = int(c.n_real), int(c.binding.user)
        keep = slice(max(0, n_real - self.rows), n_real)
        lg = ttnn.matmul(
            x,
            moe.w_router,
            compute_kernel_config=moe.ckc_router,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
        )  # the router's own matmul, again
        try:
            logits = self.io.read(lg, 0).reshape(-1, E)[:n_real]
        finally:
            ttnn.deallocate(lg)
        xr = self.io.read(x, 0).reshape(-1, H)[keep].to(torch.bfloat16)
        idx = [self.io.read(r.idx, d).reshape(-1, K)[:n_real].to(torch.int64) for d in range(self.io.k)]
        sc = self.io.read(r.scores, 0).reshape(-1, K)[keep].float()
        self.sp4[(lane, L)] = dict(
            pos0=int(c.pos0), n_real=n_real, x=xr, logits_dev=logits[keep].clone(), idx_dev=idx[0][keep].clone(), scores_dev=sc,
            idx_replicated=all(torch.equal(idx[0], t) for t in idx[1:]),
            stats_dev=router_stats(logits[keep]), stats_host=router_stats(host_logits(xr, w)),
            m89_ulp_all=router_stats(logits)["m89_ulp"],
        )  # fmt: skip

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(n=self.n, lanes=self.lanes, rows=self.rows, dec=self.dec, sp4=self.sp4), path)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "analyze":
        sys.exit("usage: python router_tap.py analyze <router_tap/<label>.pt>")
    print("\n".join(report(analyze(torch.load(sys.argv[2], weights_only=False)))))
