# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Chip gate R for ``QWEN4_RESET=device`` (ttnn/reset_fast.py): the old host-upload reset and the new device-side zeroing, in ONE process on the SAME state buffers.

``run`` per mode in order host, device, device_copy (= ``QWEN4_RESET_METHOD=copy``: zeros_like + copy only, the fallback's cost), host (repeat = control):
  1. dirty state: the decode feed of the prompts (all trace variants captured on the first one) + ``steps`` pipelined decode steps; a cheap probe reads the first tensor of every state kind
     and requires it to be non-zero (a reset of an already-zero state proves nothing);
  2. ``repeats`` timed ``reset_state`` + device sync (``reset_s``; the first one is right after the dirty state);
  3. after the first reset of the FIRST host and the FIRST device mode: a digest of EVERY state tensor on EVERY device (blake2b of the raw bits + count of non-zero bit patterns, so -0.0 counts)
     and the buffer address of every state tensor (captured traces hold them) before and after the whole mode;
  4. tokens, two routes, same ``steps`` pipelined decode steps from fixed tokens: (a) after the decode feed of step 1 (its reset ran in this mode, traced replays only: the DETERMINISTIC route, the verdict);
     (b) after ``prefill_batch`` (SP4; it resets in the current mode first), REPORT ONLY: the first chip run (a25fb640a2f, B=4) found host#1 vs host#2 differing on this route (SP4 + decode not run-to-run deterministic).
     The tokens after the new reset must equal the tokens after the old.
Pass = host and device digests equal AND all-zero, addresses unchanged in every mode, tokens equal host vs device (host#1 vs host#2 is the determinism control: if it differs, the token check
cannot be judged and the verdict says so).  Fallbacks of ``reset_fast.zero_`` (fill refused -> zeros_like + copy) are counted, not a failure.  Plain ``Qwen4Model`` only.
"""

import hashlib
import os
import random
import statistics
import time

import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import reset_fast
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

MODES = ("host", "device", "device_copy", "host")
DIGEST_MODES = ("host", "device")  # digests on the first occurrence of these (the full readback is the slow part)


def state_tensors(model) -> list:
    """``[(name, device tensor)]`` for everything ``reset_state`` zeroes: GDN state + conv ring, QSA KV / index / ring, the PLE ring."""
    out = []
    for i, layer in enumerate(model.layers):
        if layer.kind == "gdn":
            out.append((f"L{i}.gdn_state", layer.mix.state))
            out += [(f"L{i}.gdn_ring{j}", t) for j, t in enumerate(layer.mix.ring)]
        else:
            ch = layer.mix.chain
            out += [(f"L{i}.qsa_{k}", getattr(ch, k)) for k in ("kv", "idx", "ring")]
    ple = getattr(getattr(model, "parts", None), "ple", None)
    if ple is not None:
        out += [(f"ple_slot{j}", t) for j, t in enumerate(ple.slots)] if ple.ring else [("ple_state", ple.state)]
    return out


def shards(t) -> list:
    """The per-device host copies of a mesh tensor."""
    import ttnn

    try:
        parts = ttnn.get_device_tensors(t)
    except Exception:  # noqa: BLE001  a single-device tensor
        parts = [t]
    return [ttnn.to_torch(p) for p in parts]


def digest(x: torch.Tensor) -> tuple:
    """(blake2b of the raw bits, number of non-zero bit patterns)."""
    bits = x.detach().contiguous().reshape(-1)
    bits = bits.view({1: torch.int8, 2: torch.int16, 4: torch.int32}[bits.element_size()])
    return hashlib.blake2b(bits.numpy().tobytes(), digest_size=8).hexdigest(), int((bits != 0).sum())


def snapshot(model) -> dict:
    """name -> [(digest, nonzero) per device]; streamed tensor by tensor (host RAM stays small)."""
    return {name: [digest(x) for x in shards(t)] for name, t in state_tensors(model)}


def addresses(model) -> dict:
    return {name: t.buffer_address() for name, t in state_tensors(model)}


def dirty_probe(model) -> dict:
    """The first tensor of every state kind must be non-zero (name -> non-zero count of device 0)."""
    seen, out = set(), {}
    for name, t in state_tensors(model):
        kind = name.split(".", 1)[-1].rstrip("0123456789")
        if kind not in seen:
            seen.add(kind)
            out[name] = digest(shards(t)[0])[1]
    return out


def where(a, b) -> str:
    """Where two token records ``(first tokens | None, [per-step lane tokens])`` first differ: 'equal' | 'first token, lanes [..]' | 'window step k, lanes [..]'."""
    if a == b:
        return "equal"
    (fa, wa), (fb, wb) = a, b
    if fa != fb:
        return f"first token, lanes {[i for i, (x, y) in enumerate(zip(fa, fb)) if x != y]}"
    for k, (x, y) in enumerate(zip(wa, wb)):
        if x != y:
            return f"window step {k}, lanes {[i for i, (p, q) in enumerate(zip(x, y)) if p != q]}"
    return f"window length {len(wa)} vs {len(wb)}"


def classes(a, b, live: int) -> dict:
    """Token differences of two records ``(first tokens | None, [per-step lane tokens])`` per lane class: live lanes (< ``live``) and dead lanes (>= ``live``): the steps and lanes that differ over ALL steps
    (not only the first), and the live lanes whose first token differs."""
    (fa, wa), (fb, wb) = a, b
    out = {}
    for name, sel in (("live", lambda lane: lane < live), ("dead", lambda lane: lane >= live)):
        diff = [[lane for lane, (p, q) in enumerate(zip(x, y)) if sel(lane) and p != q] for x, y in zip(wa, wb)]
        out[name] = dict(
            steps=[k for k, d in enumerate(diff) if d], lanes=sorted({lane for d in diff for lane in d}), of_steps=len(wa),
            first_token_lanes=[lane for lane, (p, q) in enumerate(zip(fa or [], fb or [])) if sel(lane) and p != q],
        )  # fmt: skip
    return out


def _mode(mode: str) -> None:
    os.environ[reset_fast.ENV] = "host" if mode == "host" else "device"
    if mode == "device_copy":
        os.environ[reset_fast.METHOD_ENV] = "copy"
    else:
        os.environ.pop(reset_fast.METHOD_ENV, None)


def run(model, driver, io, n, *, seed=0, steps=16, repeats=3, modes=MODES, rec=print) -> dict:
    if hasattr(model, "feed_prompts"):
        raise SystemExit("reset gate: plain Qwen4Model only")
    B = model.opts.live
    rng = random.Random(seed)
    prompts = [[rng.randrange(1000, 150000) for _ in range(n)] for _ in range(B)]
    fixed = torch.zeros(model.opts.users, dtype=torch.int64)
    fixed[:B] = torch.arange(B) + 1000
    saved = {k: os.environ.get(k) for k in (reset_fast.ENV, reset_fast.METHOD_ENV)}
    snaps, toks, ftoks, rows, notes = {}, {}, {}, [], []

    def window():
        if not model.can_pipeline(n, steps):
            raise SystemExit(f"reset gate: n={n} steps={steps} cannot pipeline (variants not captured)")
        res = model.decode_pipelined(fixed, n, steps)
        entry._sync(io)
        return [torch.as_tensor(r.tokens).reshape(-1).tolist() for r in res]

    try:
        _mode("host")
        entry._feed_plain(model, prompts, io)  # cold: captures every trace variant
        for k, mode in enumerate(modes):
            _mode(mode)
            fb0 = dict(reset_fast.STATS)
            entry._feed_plain(model, prompts, io)  # resets in this mode, then n traced teacher-forced steps (no SP4)
            ftoks[k] = (
                None,
                window(),
            )  # the DETERMINISTIC token route (traced replays only); it also leaves the state dirty
            probe = dirty_probe(model)
            addr0, reset_s = addresses(model), []
            for i in range(repeats):
                t0 = time.perf_counter()
                model.reset_state()
                entry._sync(io)
                reset_s.append(round(time.perf_counter() - t0, 3))
                if i == 0 and mode in DIGEST_MODES and mode not in snaps:
                    t1 = time.perf_counter()
                    snaps[mode] = snapshot(model)
                    notes.append(f"{mode} digest readback {time.perf_counter() - t1:.1f} s")
            pf = entry.prefill_batch(model, prompts, driver=driver, io=io, mode_="sp4", strict=True)
            toks[k] = (list(pf.first), window())
            row = dict(
                ev="reset_gate_mode", B=B, n=n, mode=mode, k=k, reset_s=reset_s,
                reset_median_s=statistics.median(reset_s), dirty_nonzero=probe,
                addr_same=addresses(model) == addr0, sp4_first=toks[k][0],
                fallbacks={x: reset_fast.STATS[x] - fb0[x] for x in fb0},
            )  # fmt: skip
            rec(**row)
            rows.append(row)
    finally:
        for key, v in saved.items():
            if v is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = v
    first = {m: i for i, m in reversed(list(enumerate(modes)))}  # index of the FIRST run of each mode
    hs, ds = snaps.get("host"), snaps.get("device")
    diff = sorted(x for x in (hs or {}) if hs.get(x) != (ds or {}).get(x))
    nonzero = {m: sorted(x for x, v in s.items() if any(nz for _, nz in v)) for m, s in snaps.items()}
    med = {m: statistics.median(r["reset_median_s"] for r in rows if r["mode"] == m) for m in {r["mode"] for r in rows}}
    host_ks = [i for i, m in enumerate(modes) if m == "host"]
    v = dict(
        ev="reset_gate_verdict", B=B, n=n,
        digests_equal=hs is not None and ds is not None and not diff, differing=diff[:10],
        all_zero=all(not x for x in nonzero.values()) and bool(snaps), nonzero_tensors={m: x[:10] for m, x in nonzero.items()},
        dirty_ok=all(all(c > 0 for c in r["dirty_nonzero"].values()) for r in rows),
        addr_same=all(r["addr_same"] for r in rows), tensors=len(hs or {}),
        tokens_equal=ftoks[host_ks[0]] == ftoks[first["device"]] if "device" in first else None,
        tokens_equal_copy=ftoks[host_ks[0]] == ftoks[first["device_copy"]] if "device_copy" in first else None,
        host_repeat_equal=ftoks[host_ks[0]] == ftoks[host_ks[-1]] if len(host_ks) > 1 else None,
        sp4_tokens_equal=toks[host_ks[0]] == toks[first["device"]] if "device" in first else None,
        sp4_tokens_equal_copy=toks[host_ks[0]] == toks[first["device_copy"]] if "device_copy" in first else None,
        sp4_host_repeat_equal=toks[host_ks[0]] == toks[host_ks[-1]] if len(host_ks) > 1 else None,
        reset_median_s=med, fallbacks=dict(reset_fast.STATS), notes=notes,
    )  # fmt: skip
    if med.get("device"):
        v["speedup"] = round(med["host"] / med["device"], 1)
    ref = {"feed": (ftoks, host_ks[0]), "sp4": (toks, host_ks[0])}
    for name, (tk, k0) in ref.items():  # where each mode's tokens first differ from host#1
        v[f"{name}_where"] = {f"{m}#{k}": where(tk[k0], tk[k]) for k, m in enumerate(modes) if k != k0}
    for name, tk in (
        ("feed", ftoks),
        ("sp4", toks),
    ):  # every pair of runs, per lane class (live < B, dead >= B), over ALL steps
        v[f"{name}_classes"] = {
            f"{i}-{j}": classes(tk[i], tk[j], B) for i in range(len(modes)) for j in range(i + 1, len(modes))
        }
    if v["host_repeat_equal"] is False:
        notes.append("CONTROL: host#1 and host#2 decode-feed window tokens differ: the token check cannot be judged")
    if v["sp4_host_repeat_equal"] is False:
        notes.append("SP4 route: host#1 and host#2 tokens differ (report only: the verdict uses the decode-feed route)")
    v["pass"] = bool(
        v["digests_equal"] and v["all_zero"] and v["dirty_ok"] and v["addr_same"] and v["tokens_equal"]
        and v["tokens_equal_copy"] is not False and v["host_repeat_equal"] is not False
    )  # fmt: skip
    rec(**v)
    return v
