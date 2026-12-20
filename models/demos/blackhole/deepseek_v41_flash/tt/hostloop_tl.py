# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_HOSTLOOP_TL=1 (instrumentation only, default off): where the served host time between two verify rounds goes.

The device runs B2 (the drafter, ~3 ms) after a verify returns; everything the host does from that return to the next verify's first
enqueue is on the device's critical path beyond B2. The TT platform runs vLLM's uni executor, so the engine loop, the scheduler, the
plugin's model runner and this adapter share one process and one thread: wrapping their methods here times the whole gap with no plugin
change. Per gap (verify exit -> next verify entry) it keeps the inclusive time inside each wrapped method, whether a prefill ran in the gap,
and whether the batch is unchanged (same rows, same users, no slot remap, no prefill: the case a device-fed first trace part could take).

Every ``DSV41_HOSTLOOP_TL_EVERY`` gaps (default 1024) it logs, over the gaps with no prefill: gap mean / p50 / p90 and each method's mean /
p50, the share of unchanged batches over all gaps, and the adapter's verify "pre" (entry -> first enqueue). ``DSV41_HOSTLOOP_TL_DUMP=<path>``
appends one JSON line per gap.

The device idles from the end of the drafter (trace B2) until the next verify's first trace part is enqueued. When the host reached B2's event
before B2 ended ("waited"), B2 ends where that wait returns, so the exposed idle is that return -> part 0 enqueued. ``mark`` records the steps of
that chain (finish_tail's wait, _resolve_tail's end, _spec_verify's entry, _round's entry, after _ensure / _use, around part 0's enqueue); the
same report adds, over the chains closed since the last one: the waited share, the exposed idle mean / p50 / p90 and each step's mean / p50.
"""

import functools
import json
import os
import threading
import time

ON = os.environ.get("DSV41_HOSTLOOP_TL", "0") == "1"
EVERY = int(os.environ.get("DSV41_HOSTLOOP_TL_EVERY", "1024"))
DUMP = os.environ.get("DSV41_HOSTLOOP_TL_DUMP", "")
pc = time.perf_counter

_S = dict(open=None, cur={}, depth={}, frames={}, pf=0, sig=None, recs=[], n=0, unch=0, all=0, tid=None, log=print)
_T = {}  # marks of the chain after the drafter's event (cleared when part 0 is enqueued or a prefill runs)
_TR = []  # closed chains: dict of step -> s, plus "waited"
# (from, to, name): B2 read-back parse + k choice, adapter entry up to _spec_verify, verify pre, round pre (GC / hooks / ensure / use),
# force / cap / ctrl upload, the execute_trace call of part 0
TSEG = (
    ("ev", "rt", "tail"),
    ("rt", "sv", "entry"),
    ("sv", "r0", "v_pre"),
    ("r0", "eu", "ens_use"),
    ("eu", "p0", "ctrl"),
    ("p0", "p0x", "enq0"),
)
WAIT_S = 3e-4  # (same threshold as _resolve_tail's "waited")


def mark(k):
    """One step of the post-drafter chain (callers check ``ON`` first). "p0x" closes the chain when it holds the drafter's event."""
    t = pc()
    if k == "tw":
        _T.clear()
    _T[k] = t
    if k == "p0x":
        if "ev" in _T and "tw" in _T and all(a in _T and b in _T for a, b, _ in TSEG):
            rec = {nm: _T[b] - _T[a] for a, b, nm in TSEG}
            if "pt" in _T:  # (optional split of "tail": the read-back parse, then note_round / k choice)
                rec["parse"] = _T["pt"] - _T["ev"]
            rec["waited"] = _T["ev"] - _T["tw"] > WAIT_S
            rec["exposed"] = _T["p0x"] - _T["ev"]
            _TR.append(rec)
        _T.clear()


def _wrap(cls, attr, name):
    """Time spent in ``cls.attr`` inside the gap, outermost call only. A call that spans a verify (execute_model, decode_forward ...) counts
    its part before the verify in the closing gap and its part after it in the next one."""
    f = getattr(cls, attr, None)
    if f is None or getattr(f, "_hltl", False):
        return False

    @functools.wraps(f)
    def w(*a, **k):
        if threading.get_ident() != _S["tid"]:
            return f(*a, **k)
        d, fr = _S["depth"], _S["frames"]
        d[name] = d.get(name, 0) + 1
        if d[name] == 1:
            fr[name] = pc()
        try:
            return f(*a, **k)
        finally:
            d[name] -= 1
            if d[name] == 0:
                t = fr.pop(name, None)
                if t is not None:
                    c = _S["cur"]
                    c[name] = c.get(name, 0.0) + pc() - t

    w._hltl = True
    setattr(cls, attr, w)
    return True


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def _close(gen, sig):
    t0, cur = _S["open"], _S["cur"]
    now = pc()
    gap = now - t0
    for nm, t in _S["frames"].items():  # (calls still open across the verify: their part so far)
        if t is not None:
            cur[nm] = cur.get(nm, 0.0) + now - max(t, t0)
    unch = sig is not None and sig == _S["sig"] and _S["pf"] == 0
    rec = {"gap": gap, "pf": _S["pf"], "unch": unch, **cur}
    _S["all"] += 1
    _S["unch"] += int(unch)
    if _S["pf"] == 0:
        _S["recs"].append(rec)
    else:
        _S.setdefault("pfrecs", []).append(rec)
    if DUMP:
        with open(DUMP, "a") as f:
            f.write(json.dumps({k: (round(v * 1e3, 4) if isinstance(v, float) else v) for k, v in rec.items()}) + "\n")
    if _S["all"] % EVERY == 0:
        _report()


def _report():
    recs = _S["recs"]
    if recs:
        gaps = [1e3 * r["gap"] for r in recs]
        # host work = the gap minus the wait for the drafter's read-back (_resolve_tail: B2 still running when the host gets there)
        host = [1e3 * (r["gap"] - r.get("a._resolve_tail", 0.0)) for r in recs]
        names = sorted({k for r in recs for k in r if k not in ("gap", "pf", "unch")})
        parts = []
        for nm in names:
            xs = [1e3 * r.get(nm, 0.0) for r in recs]
            parts.append(f"{nm} {sum(xs) / len(xs):.3f}/{_pct(xs, 0.5):.3f}")
        _S["log"](
            f"HOSTLOOP_TL over {_S['all']} gaps ({len(recs)} without prefill): gap mean {sum(gaps) / len(gaps):.3f} p50 {_pct(gaps, 0.5):.3f} "
            f"p90 {_pct(gaps, 0.9):.3f} ms; host work (gap - drafter wait) mean {sum(host) / len(host):.3f} p50 {_pct(host, 0.5):.3f} ms; batch unchanged {100.0 * _S['unch'] / max(1, _S['all']):.1f} %; inclusive mean/p50 ms: "
            + ", ".join(parts)
        )
    pf = _S.get("pfrecs") or []
    if pf:
        # gaps with a prefill: the prefill step, then the decode step that adds back every row the prefill step did not schedule
        g = [1e3 * r["gap"] for r in pf]
        u = [1e3 * r.get("TTMode._update_states", 0.0) for r in pf]
        _S["log"](
            f"HOSTLOOP_TL prefill gaps {len(pf)}: gap mean {sum(g) / len(g):.3f} p50 {_pct(g, 0.5):.3f} ms; TTMode._update_states mean "
            f"{sum(u) / len(u):.3f} p50 {_pct(u, 0.5):.3f} p90 {_pct(u, 0.9):.3f} max {max(u):.3f} ms"
        )
    _S.update(recs=[], unch=0, all=0, pfrecs=[])
    _report_tail()


def _report_tail():
    trs = list(_TR)
    _TR.clear()
    if not trs:
        return
    w = [r for r in trs if r["waited"]]
    msg = f"HOSTLOOP_TL tail over {len(trs)} drafter waits: host waited for B2 in {100.0 * len(w) / len(trs):.1f} %"
    if w:
        ex = [1e3 * r["exposed"] for r in w]
        msg += (
            f"; waited rounds: device idle after B2 (B2 event -> part 0 enqueued) mean {sum(ex) / len(ex):.3f} p50 {_pct(ex, 0.5):.3f} "
            f"p90 {_pct(ex, 0.9):.3f} ms; steps mean/p50 ms: "
            + ", ".join(
                f"{nm} {sum(1e3 * r[nm] for r in w) / len(w):.3f}/{_pct([1e3 * r[nm] for r in w], 0.5):.3f}"
                for _, _, nm in TSEG
            )
        )
    wp = [1e3 * r["parse"] for r in w if "parse" in r]
    if wp:
        msg += f"; of tail, read-back parse {sum(wp) / len(wp):.3f}/{_pct(wp, 0.5):.3f}"
    nw = [1e3 * r["exposed"] for r in trs if not r["waited"]]
    if nw:
        msg += f"; not waited ({len(nw)}): event -> part 0 mean {sum(nw) / len(nw):.3f} ms (+ the unknown time B2 was already done)"
    _S["log"](msg)


def install(gen, log=None):
    """Wrap the engine loop, scheduler, executor, model runner and this adapter (``gen``: the DeepseekV41ForCausalLM instance)."""
    if not ON:
        return False
    if log is not None:
        _S["log"] = log
    G = type(gen)
    done = []
    sv = G._spec_verify

    @functools.wraps(sv)
    def spec_verify(self, *a, **k):
        sp = k.get("start_pos", a[1] if len(a) > 1 else None)
        try:
            live = tuple(int(x) >= 0 for x in sp.reshape(sp.shape[0], -1)[:, 0].tolist())
            sig = None if k.get("slot_remap") is not None else (live, tuple(self.slots.phys[: len(live)]))
        except Exception:  # noqa: BLE001
            sig = None
        if _S["open"] is not None and threading.get_ident() == _S["tid"]:
            _close(self, sig)
        _S["sig"] = sig
        if _S["tid"] != threading.get_ident():
            _S.update(tid=threading.get_ident(), depth={}, frames={})
        st = self._sstat_dict()
        pre0 = st["pre"]
        try:
            return sv(self, *a, **k)
        finally:
            t = pc()
            _S["cur"] = {"v_pre": st["pre"] - pre0}
            fr = _S["frames"]
            for nm in fr:  # (open calls resume counting in the new gap)
                fr[nm] = t
            _S["pf"] = 0
            _S["open"] = t

    spec_verify._hltl = True
    if not getattr(sv, "_hltl", False):  # (a second install wraps nothing twice)
        G._spec_verify = spec_verify
    pf = G.prefill_forward

    @functools.wraps(pf)
    def prefill_forward(self, *a, **k):
        _S["pf"] += 1
        _T.clear()
        return pf(self, *a, **k)

    prefill_forward._hltl = True
    if not getattr(pf, "_hltl", False):
        G.prefill_forward = prefill_forward
    for attr in ("decode_forward", "_resolve_tail", "propose_draft_tokens", "_flush_keys"):
        _wrap(G, attr, "a." + attr) and done.append("a." + attr)
    targets = [
        ("vllm.v1.engine.core", "EngineCore", ("post_step", "_process_aborts_queue")),
        ("vllm.v1.engine.core", "EngineCoreProc", ("_process_input_queue",)),
        ("vllm.v1.executor.uniproc_executor", "UniProcExecutor", ("execute_model", "sample_tokens")),
        ("vllm_tt_plugin.scheduler", "TTScheduler", ("schedule", "update_from_output", "get_grammar_bitmask", "update_draft_token_ids")),
        ("vllm_tt_plugin.worker", "TTWorker", ("take_draft_token_ids",)),
        (
            "vllm_tt_plugin.model_runner",
            "TTModelRunner",
            ("build_model_input", "_update_states", "_prepare_model_inputs", "_finish_spec_decode", "walk_spec_acceptance",
             "commit_spec_acceptance", "build_spec_runner_output", "propose_after_plain_step", "sample_tokens", "execute_model"),
        ),  # fmt: skip
    ]
    import importlib

    for mod, cls, attrs in targets:
        try:
            C = getattr(importlib.import_module(mod), cls)
        except Exception as e:  # noqa: BLE001
            _S["log"](f"HOSTLOOP_TL: {mod}.{cls} not wrapped ({e!r})")
            continue
        for attr in attrs:
            nm = f"{cls[:6]}.{attr}"
            _wrap(C, attr, nm) and done.append(nm)
    _S["log"](f"HOSTLOOP_TL: timing {len(done)} methods per gap: {', '.join(done)}")
    return True
