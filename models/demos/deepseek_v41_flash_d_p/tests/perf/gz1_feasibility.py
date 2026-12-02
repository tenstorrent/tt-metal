# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GZ.1 step 1 (CPU only, no device): which packed gather deadlines are feasible, from a stamped A/B run.

Input: the raw json test_gather_engine_ab.py writes (GE_RAW): per cell and side the stamped runs, each with the
regions in launch order (key, exposed, compute span on the worst chip: ``per_region``), the engine table's pieces in
table order (``plan.piece_est``: kind K / H, source, est ms at the engine's planning rate
tt/gather_hide.ENGINE_BYTES_MS, ready bit) and the deadline drains measured (``drains``).

Model of the walk (the engine's rules, tt/gather_engine.py, at the planning rate; MoE excluded: never a window):
  - windows: every gather-hide region (attention phases, the index-key decodes, tails, top-k; with
    GATHER_ENGINE_SCORE=on the indexer score), each its median compute span;
  - readiness: K(s) after the decodes' region; H of the first source from the start, the others after the first
    region (their packs are the first region's trailing steps, PACKS_A_REGION);
  - consumers: K(s) before ('score', s) (the indexer score; it follows ('tails', s)), H(s) before ('attn', s) (sparse_sdpa,
    after ('topk', s)); GE.1's ``source`` order has one deadline a source at the score: H(s) and K(s) both;
  - at a deadline the pieces up to it in table order not sent yet go serially (the drain): its exposure.
Per deadline: the link time needed (est ms of every piece up to it in table order: the walk is serial) against the
windows before the consumer: slack = window - need (< 0: infeasible by that much whatever the order), and the
simulated drain (readiness and the order included).

    python -m models.demos.deepseek_v41_flash_d_p.tests.perf.gz1_feasibility /tmp/gz1_ab.json [--md out.md]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict


def _key(k: str):
    """ "('attn', 2)" -> ("attn", 2); "('dec',)" -> ("dec", None)."""
    t = k.strip("()").replace("'", "").split(",")
    name = t[0].strip()
    v = t[1].strip() if len(t) > 1 and t[1].strip() else None
    return name, (int(v) if v is not None else None)


def regions(stamped: list) -> list:
    """[(name, layer, median compute ms)] in launch order, from the stamped runs (median over the runs whose region
    sequence equals the first's)."""
    seqs = [tuple(k for k, _, _ in x.get("per_region") or []) for x in stamped]
    if not seqs:
        return []
    ref = seqs[0]
    per = defaultdict(list)
    for x, sq in zip(stamped, seqs):
        if sq != ref:
            continue
        for i, (_, _, c) in enumerate(x["per_region"]):
            per[i].append(c)
    return [(*_key(k), statistics.median(per[i])) for i, k in enumerate(ref)]


def simulate(regs: list, pieces: list, order: str, look: bool, score: bool, early: bool = False) -> dict:
    """The walk over ``regs`` (score regions dropped when ``score`` is off) with ``pieces`` [(kind, s, ms)] in the
    chosen table order; ``early`` (GATHER_ENGINE_KEYS_EARLY): the decodes split by source (each source's share by its
    key piece's size), K(s) ready after its part. Returns per deadline (kind, s): need, window (every window before
    the consumer), ready_window (the windows from the deadline's last piece's readiness to the consumer), drain (ms)."""
    srcs = sorted({s for _, s, _ in pieces})
    kms = {s: ms for k, s, ms in pieces if k == "K"}
    if early and kms:
        out_regs = []
        for name, layer, c in regs:
            if name != "dec":
                out_regs.append((name, layer, c))
                continue
            tot = sum(kms.values())
            for s in sorted(kms):
                out_regs.append(("dec_k", s, c * kms[s] / tot))
        regs = out_regs
    by = {(k, s): ms for k, s, ms in pieces}
    table = []  # [(kind, s, ms)]
    for s in srcs:
        seq = ("K", "H") if order == "consumer" else ("H", "K")
        for k in seq:
            if (k, s) in by:
                table.append((k, s, by[(k, s)]))
    left = [ms for _, _, ms in table]
    # deadlines in table order: (kind, s, index of its last piece, consumer region (name, layer))
    dls = []
    for s in srcs:
        if order == "consumer":
            if ("K", s) in by:
                dls.append(("k", s, table.index(("K", s, by[("K", s)])), ("score", s)))
            if ("H", s) in by:
                dls.append(("h", s, table.index(("H", s, by[("H", s)])), ("attn", s)))
        else:
            idx = max(i for i, (_, s2, _) in enumerate(table) if s2 == s)
            dls.append(("all", s, idx, ("score", s)))
    first = srcs[0] if srcs else None
    keys_ready, packed_rest = set(), False
    out, window, need_done = {}, 0.0, set()

    def ready(i):
        k, s, _ = table[i]
        if k == "K":
            return s in keys_ready
        return s == first or packed_rest

    def walk(budget):
        i = 0
        while budget > 1e-9 and i < len(table):
            if left[i] <= 1e-9:
                i += 1
                continue
            if not ready(i):
                if look:
                    i += 1
                    continue
                return
            t = min(budget, left[i])
            left[i] -= t
            budget -= t

    cum_window = 0.0
    ready_at = {}  # (kind, s) of a deadline's last piece -> cum_window when it became ready
    for k, s, _ in table:
        if k == "H" and s == first:
            ready_at[("H", s)] = 0.0
    for t, (name, layer, c) in enumerate(regs + [("end", None, 0.0)]):
        for d in dls:
            kd, s, idx, cons = d
            if (kd, s) in need_done or ((name, layer) != cons and name != "end"):
                continue  # (a consumer after the last region the run launched: met at the end, every window before it)
            drain = sum(left[: idx + 1])
            for j in range(idx + 1):
                left[j] = 0.0
            need = sum(ms for _, _, ms in table[: idx + 1])
            lk = table[idx][:2]
            rw = cum_window - ready_at.get(lk, cum_window)
            out[(kd, s)] = dict(
                need=round(need, 3),
                own=round(table[idx][2], 3),
                window=round(cum_window, 3),
                ready_window=round(rw, 3),
                drain=round(drain, 3),
            )
            need_done.add((kd, s))
        if name == "end":
            break
        if name == "score" and not score:
            continue
        walk(c)
        cum_window += c
        if name == "dec":
            keys_ready |= set(kms)
            for s in kms:
                ready_at.setdefault(("K", s), cum_window)
        if name == "dec_k":
            keys_ready.add(layer)
            ready_at.setdefault(("K", layer), cum_window)
        if t == 0:
            packed_rest = True
            for k, s, _ in table:
                if k == "H":
                    ready_at.setdefault(("H", s), cum_window)
    for d in dls:  # (a consumer with no region in the run: drained at the end)
        if (d[0], d[1]) not in out:
            out[(d[0], d[1])] = dict(need=None, own=None, window=round(cum_window, 3), ready_window=None, drain=None)
    return out


def analyse(raw: dict) -> dict:
    """Per cell: the regions, the pieces and per scenario (before = GE.1: source order, strict, no score window;
    after = GZ.1: consumer order, lookahead, the score a window) the deadlines' need / window / drain."""
    res = {}
    for cell, r in raw.get("raw", raw).items():
        on = r.get("on", {}).get("stamped") or []
        off = r.get("off", {}).get("stamped") or []
        if not (on or off):
            continue
        # the timeline: the side that launched the most regions (GATHER_ENGINE_SKIP skips regions once the walk's
        # estimate is used up), the other side's score spans inserted after each source's tails region
        r_on, r_off = regions(on), regions(off)
        base = r_off if len(r_off) >= len([r for r in r_on if r[0] != "score"]) else r_on
        scores = {lay: c for n, lay, c in r_on + r_off if n == "score"}
        regs = []
        for n, lay, c in base:
            if n == "score":
                continue
            regs.append((n, lay, c))
            if n == "tails" and lay in scores:
                regs.append(("score", lay, scores[lay]))
        pe = []
        for x in on + off:
            pe = (x.get("plan") or {}).get("piece_est") or pe
            if pe:
                break
        pieces = [(k, int(s), float(ms)) for k, s, ms, _ in pe]
        if not pieces:
            continue
        res[cell] = dict(
            regions=regs,
            pieces=pieces,
            before=simulate(regs, pieces, "source", False, False),
            after=simulate(regs, pieces, "consumer", True, True, early=True),
            no_early=simulate(regs, pieces, "consumer", True, True),
            order_only=simulate(regs, pieces, "consumer", False, False),
            score_only=simulate(regs, pieces, "source", False, True),
        )
    return res


def render(res: dict, rate_mb_ms: float = 29.0) -> str:
    lines = []
    for cell, a in res.items():
        lines += [f"### {cell}", ""]
        win = defaultdict(float)
        for n, _, c in a["regions"]:
            win[n] += c
        lines.append(
            "Windows (median compute ms, worst chip): "
            + ", ".join(f"{k} {v:.2f}" for k, v in sorted(win.items()))
            + f"; pieces (est ms at {rate_mb_ms:.0f} MB/ms a chip received; MB a chip = ms x {rate_mb_ms:.0f}): "
            + ", ".join(f"{k}({s}) {ms:.2f}" for k, s, ms in a["pieces"])
        )
        lines += [
            "",
            "| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows "
            "before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for scen in ("before", "no_early", "after"):
            for (kd, s), v in a[scen].items():
                cons = {
                    "k": "keys before score",
                    "h": "history before sparse_sdpa",
                    "all": "keys + history before score",
                }[kd]
                if v["need"] is None:
                    lines.append(f"| {kd}{s} ({cons}) | {scen} | - | - | {v['window']:.2f} | - | - | - |")
                    continue
                sl = v["window"] - v["need"]
                lines.append(
                    f"| {kd}{s} ({cons}) | {scen} | {v['own']:.2f} | {v['need']:.2f} | {v['window']:.2f} | {sl:+.2f}"
                    f"{' **infeasible**' if sl < 0 else ''} | {v['ready_window']:.2f} | {v['drain']:.2f} |"
                )
        tot = {
            sc: sum((v["drain"] or 0.0) for v in a[sc].values())
            for sc in ("before", "order_only", "score_only", "no_early", "after")
        }
        lines += [
            "",
            "Simulated drains a chunk (ms): "
            + ", ".join(f"{k} {v:.2f}" for k, v in tot.items())
            + " (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the "
            "score window; no_early: consumer order + lookahead + score window; after: + keys early)",
            "",
        ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--md")
    a = ap.parse_args()
    with open(a.raw) as f:
        raw = json.load(f)
    md = render(analyse(raw))
    print(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)


if __name__ == "__main__":
    main()
