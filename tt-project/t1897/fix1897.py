"""t1897 device fixture of the Sol route's explicit sink block set. A rig file, not part of the branch.

One 4x8 mesh open; no weights, no render, no transformer. Rows go to $T1897_OUT (a JSON list, rewritten after every
row) and to stdout as `ROW <json>`; a row is {"cell", "ok", details}. A mismatch or an exception is a row with ok
false and the later parts still run: pytest fails only when the test cannot run at all.

A  SolRouteConstants for the v6 geometry moved in place prefix -> S -> S -> S (unsorted, duplicates) -> T -> S ->
   prefix. After every set(): every device's constants against the host (route_factors, build_route_constants) and
   against the constants task 1890 read from the device (arm v6 for the prefix, v6s for S), the buffer addresses, and
   the names passed to _upload. Then sets that must be refused before any upload.
B  The route program (SolPrepass._run_route) on 1890's saved device means, under the prefix, S and the prefix again:
   the masks against 1890's saved masks.
C  A pre-pass that holds its mask (mask_reuse 3): the hold is dropped by the calls the transformer makes when the
   request changes (constants.set, then prepare per layer).
D  ($T1897_TRACE=1) one trace around _run_route, replayed after set(S) and after set(prefix).
E  sha256 of the mapped build libraries (`LIB <sha256> <path>` lines) and of sol_prepass.py.

Fixture data: $T1897_V6 and $T1897_V6S (1890's dump folders of arms v6 and v6s), $T1897_SINK (the 57 block ids of S).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as spm
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.tensor import from_torch
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices
from models.tt_dit.utils.tracing import Tracer, live_tracers

BOX = "/mnt/raid/smarton/fasth3-d30u08/t1890"
OUT = os.environ.get("T1897_OUT", "")
DUMP_V6 = Path(os.environ.get("T1897_V6", f"{BOX}/out/v6/dump"))
DUMP_V6S = Path(os.environ.get("T1897_V6S", f"{BOX}/out/v6s/dump"))
SINK_FILE = Path(os.environ.get("T1897_SINK", f"{BOX}/in/sink-text_audio-v6.npy"))
TRACE = os.environ.get("T1897_TRACE", "1") == "1"
DEADLINE = float(os.environ.get("T1897_DEADLINE", "0") or 0)  # epoch: later parts are skipped past it
DUMPS = {"v6": DUMP_V6, "v6s": DUMP_V6S}
PRE = "f3-k002-"

SHARDS, HEADS, HEADS_DEV, DIM = 8, 56, 14, 128
RULE = dict(band=1, force_first_block=True, dense_prefix_queries=True)
CONST_KEYS = ("base", "q_full", "ones", "shsel", "const_or", "valid_blocks", "geo", "full_cols", "sink_cols", "prefix_rows")
# The names SolRouteConstants.set passes to _upload (sol_prepass.py): the first set, a set that moves the sink, a
# set whose request is another one with the same vectors (the empty set and sinks off), and every set of constants
# built while a trace is live (_trusted False).
FIRST = list(CONST_KEYS)
MOVE = ["geo", "full_cols", "sink_cols", "prefix_rows"]
SAME_VECTORS = ["geo"]
VECTORS = ("full_cols", "sink_cols", "prefix_rows")
REWRITE = ["base", "q_full", "ones", "shsel", "geo", "full_cols", "sink_cols", "prefix_rows"]
DELTA_1890 = 3303411  # mask words that differ between arms v6 and v6s (cmp1890.py "differ")
WORD = "mask word: one uint32 0/1 per (shard, head, Q block, K block) of the padded layout"
# GALAXY_RING's 4x8 row (tests/models/minimax_h3/common.py) with the trace region of test_block_topk_routing.py.
DEVICE_PARAMS = {**ring_params_8k_req_exact_devices, "l1_small_size": 65536, "trace_region_size": 50_000_000}

ROWS: list[dict] = []
STOP = {"signal": False}
LIBS: dict[str, str] = {}


def _on_term(*_):
    STOP["signal"] = True


if "--collect-only" not in sys.argv:
    # From the import on, so a stop while the mesh opens also ends in skipped parts and a closed mesh.
    signal.signal(signal.SIGTERM, _on_term)


# ----------------------------------------------------------------------------- rows


def _plain(v):
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, (tuple, set, frozenset)):
        return list(v)
    return str(v)


def row(cell: str, ok, **details) -> dict:
    r = {"cell": cell, "ok": bool(ok), **details}
    ROWS.append(r)
    sys.stdout.write("\nROW " + json.dumps(r, default=_plain) + "\n")
    sys.stdout.flush()
    if OUT:
        with open(OUT + ".tmp", "w") as f:
            json.dump(ROWS, f, indent=1, default=_plain)
        os.replace(OUT + ".tmp", OUT)
    return r


def err(e: BaseException) -> str:
    where = "; ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)[-3:])
    return f"{type(e).__name__}: {str(e)[:700]} [{where}]"


def stopped() -> str | None:
    if STOP["signal"]:
        return "stopped by SIGTERM"
    if DEADLINE and time.time() > DEADLINE:
        return "past T1897_DEADLINE"
    return None


def part(cell: str, fn, *args):
    """Run one part; an exception or a stop is a row, never a pytest failure."""
    why = stopped()
    if why:
        row(cell, False, skipped=why)
        return None
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        row(cell, False, error=err(e))
        return None


# ----------------------------------------------------------------------------- host side (no device)


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_floats(bits: np.ndarray) -> np.ndarray:
    """uint16 bf16 bit patterns as float32 (exact)."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16_bits(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """(uint16 bf16 bit patterns of a float32 read, whether no bit below the bf16 mantissa was set)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16), not bool((u & 0xFFFF).any())


_POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)


def bits_differ(a: np.ndarray, b: np.ndarray) -> int:
    """Mask words that differ between two packed masks (np.packbits along the K block axis)."""
    if a.shape != b.shape:
        raise ValueError(f"packed masks of shapes {a.shape} and {b.shape}")
    return int(_POP[a ^ b].sum(dtype=np.int64))


def same_bits(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def diff_count(dev: np.ndarray, want: np.ndarray) -> int:
    """Cells of a device read [shards, mesh rows, ...] that differ from a host value, which repeats over the devices."""
    return int((dev != np.broadcast_to(want, dev.shape)).sum())


def nonzero(d: dict):
    return {k: v for k, v in d.items() if v} or 0


def compare_constants(dev: dict, want: dict, saved: dict | None = None) -> dict:
    """Cells of every device's constants that differ from the host's (`host`) and from 1890's device read (`saved`).

    `composed` is the mask the route kernel makes with no hit, (const_or > 0.5) * valid_blocks, as iso1890.py's
    device_constants; const_or itself is compared with the sum the device composes, base + sink_cols + prefix_rows.
    """
    keys = [k for k in CONST_KEYS if k in dev]
    host = {k: diff_count(dev[k], want[k]) for k in keys}
    if "const_or" in dev and "valid_blocks" in dev:
        host["composed"] = diff_count((dev["const_or"] > 0.5).astype(np.float32) * dev["valid_blocks"], want["mask0"])
    out = {"host": host, "missing": [k for k in CONST_KEYS if k not in dev], "extra": sorted(set(dev) - set(CONST_KEYS))}
    if saved is not None:
        # 1890 saved geo as float32 of the uint32 words: the same rounding here.
        out["saved"] = {k: diff_count(dev[k].astype(np.float32), saved[k].astype(np.float32)) for k in keys}
    return out


def clean(cmp: dict) -> bool:
    return not (any(cmp["host"].values()) or any(cmp.get("saved", {}).values()) or cmp["missing"] or cmp["extra"])


def want_uploads(trusted: bool, first: bool, same_request: bool, same_vectors: bool = False) -> list[str]:
    if first:
        return FIRST
    if not trusted:
        return REWRITE
    if same_request:
        return []
    return SAME_VECTORS if same_vectors else MOVE


class Fixture:
    """1890's saved arrays of arms v6 (prefix sink) and v6s (sink S), each file checked against its meta.json sha256."""

    def __init__(self):
        self.meta = {arm: json.load(open(d / "meta.json")) for arm, d in DUMPS.items()}
        self.sha_ok: dict[str, bool] = {}
        self._files: dict = {}
        self._expect: dict = {}
        requests = {arm: sorted({tuple(r["request"]) for r in m["requests"]}) for arm, m in self.meta.items()}
        assert len(requests["v6"]) == 1 and requests["v6s"] == requests["v6"], requests
        self.rows, self.logical_n, self.sink_tokens = requests["v6"][0]
        self.route = {arm: next(d["route"] for d in m["denoise"] if "mask" in d.get("route", {})) for arm, m in self.meta.items()}
        r = self.route["v6"]
        self.tau, self.scale = float(r["prepass"]["tau"]), float(r["scale"])
        self.S = tuple(int(g) for g in np.load(SINK_FILE))
        self.T = tuple(44 if g == 43 else g for g in self.S)
        self.S_messy = tuple(reversed(self.S)) + self.S[:5] + self.S[-3:]
        self.geo = spm.SolGeometry(shards=SHARDS, rows=self.rows, logical_n=self.logical_n)
        for arm in DUMPS:  # every file the parts read, now, so a bad file is one row before any device work
            for name in ["mask.bits.npy"] + [f"const-{k}.npy" for k in CONST_KEYS] + (["qbar.u16.npy", "kc.u16.npy"] if arm == "v6" else []):
                self.load(arm, name)

    def load(self, arm: str, name: str) -> np.ndarray:
        if (arm, name) not in self._files:
            path = DUMPS[arm] / (PRE + name)
            want = self.meta[arm]["files"].get(PRE + name, {}).get("sha256")
            self.sha_ok[f"{arm}/{PRE}{name}"] = want is not None and sha_file(path) == want
            self._files[arm, name] = np.load(path)
        return self._files[arm, name]

    def saved_constants(self, arm: str) -> dict:
        return {k: self.load(arm, f"const-{k}.npy") for k in CONST_KEYS}

    def steps(self) -> list[tuple]:
        """(label, sink blocks, prefix length, the 1890 arm whose device constants this request must reproduce).
        Sinks off reach the constants as the prefix of length 0 (the pipeline's schedule.sinks False)."""
        on = self.sink_tokens
        return [
            ("prefix", None, on, "v6"),
            ("S", self.S, on, "v6s"),
            ("S again", self.S, on, "v6s"),
            ("S unsorted with duplicates", self.S_messy, on, "v6s"),
            ("T", self.T, on, None),
            ("S after T", self.S, on, "v6s"),
            ("sinks off after S", None, 0, None),
            ("S after sinks off", self.S, on, "v6s"),
            ("the empty set", (), on, None),
            ("sinks off after the empty set", None, 0, None),
            ("prefix after sinks off", None, on, "v6"),
            ("sinks off after the prefix", None, 0, None),
            ("prefix again", None, on, "v6"),
        ]

    def request(self, blocks, sink_tokens=None) -> tuple:
        """The request SolRouteConstants.set holds for this sink (sol_prepass.py)."""
        ids = spm.canonical_sink_blocks(blocks)
        tokens = self.sink_tokens if sink_tokens is None else sink_tokens
        return (self.geo.logical_n, ("prefix", tokens) if ids is None else ("blocks", ids))

    def bad_sets(self) -> list[tuple]:
        nb = self.geo.nb
        return [
            ("1222 (no row)", (1222,)),
            (f"{SHARDS * nb} (past the last block)", (SHARDS * nb,)),
            ("-1", (-1,)),
            ("S and 1222", self.S + (1222,)),
        ]

    def expect(self, blocks, sink_tokens=None) -> dict:
        """Host values of the ten device constants for a sink (numpy, shapes that repeat over the devices), and
        mask0, the mask with no hit."""
        key = self.request(blocks, sink_tokens)
        if key not in self._expect:
            geo = self.geo
            kw = dict(sink_tokens=self.sink_tokens if sink_tokens is None else sink_tokens, sink_blocks=blocks, **RULE)
            f = spm.route_factors(geo, **kw)
            c = spm.build_route_constants(geo, scale=self.scale, **kw)
            assert f["n_valid_blocks"] == c["n_valid_blocks"], (f["n_valid_blocks"], c["n_valid_blocks"])
            ones, shsel = spm._route_selectors(geo.shards)
            inv = spm._f32_bits(1.0 / f["n_valid_blocks"])
            words = [[max(0, min(geo.rows, geo.logical_n - s * geo.rows)), inv] + [0] * 30 for s in range(geo.shards)]
            e = {k: f[k].numpy() for k in ("base", "q_full", "full_cols", "sink_cols", "prefix_rows")}
            e["ones"], e["shsel"] = ones.numpy(), shsel.numpy()
            e["const_or"] = (f["base"] + f["sink_cols"] + f["prefix_rows"]).numpy()
            e["valid_blocks"] = c["valid_blocks"].numpy()
            e["geo"] = np.array(words, dtype=np.int64).reshape(geo.shards, 1, 1, 32)
            e["mask0"] = ((c["const_or"] > 0.5).float() * c["valid_blocks"]).numpy()
            self._expect[key] = e
        return self._expect[key]

    def no_hit_bits(self, blocks) -> np.ndarray:
        """The packed mask of a route with no hit, [shards, heads, nb_pad, n_blocks_pad / 8]."""
        m = self.expect(blocks)["mask0"] != 0
        return np.packbits(np.broadcast_to(m, (SHARDS, HEADS) + m.shape[2:]), axis=-1)

    def details(self) -> dict:
        bad = sorted(k for k, ok in self.sha_ok.items() if not ok)
        same_means = all(
            self.meta["v6"]["files"][PRE + n]["sha256"] == self.meta["v6s"]["files"][PRE + n]["sha256"]
            for n in ("qbar.u16.npy", "kc.u16.npy")
        )
        return {
            "request": [self.rows, self.logical_n, self.sink_tokens],
            "tau": self.tau,
            "scale": self.scale,
            "scale_is_1_over_sqrt_128": self.scale == 1.0 / math.sqrt(DIM),
            "S": len(self.S),
            "S_is_sorted_unique": list(self.S) == sorted(set(self.S)),
            "T_differs_in": sorted(set(self.S) ^ set(self.T)),
            "S_messy_canonical_is_S": spm.canonical_sink_blocks(self.S_messy) == spm.canonical_sink_blocks(self.S),
            "files": len(self.sha_ok),
            "files_not_as_meta_sha256": bad,
            "v6_and_v6s_share_the_means": same_means,
            "ok": not bad and same_means and 43 in self.S and 44 not in self.S,
        }


# ----------------------------------------------------------------------------- device side


class Ctx:
    def __init__(self, mesh, sp, tp, num_links, topology, fx):
        self.mesh, self.sp, self.tp, self.num_links, self.topology, self.fx = mesh, sp, tp, num_links, topology, fx
        self.consts = self.log = self.pre = self.q_bar = self.kc = self._ccl = self.addr0 = None
        self.masks: dict[str, np.ndarray] = {}

    def ccl(self):
        if self._ccl is None:
            self._ccl = CCLManager(mesh_device=self.mesh, num_links=self.num_links, topology=self.topology)
        return self._ccl

    def constants(self):
        if self.consts is None:
            self.consts = spm.SolRouteConstants(self.mesh, self.sp, self.fx.geo)
            self.log = UploadLog(self.consts)
        return self.consts


class UploadLog:
    """The names a SolRouteConstants passes to _upload: the bound method wrapped on the instance."""

    def __init__(self, consts):
        self.names: list[str] = []
        inner = consts._upload

        def counted(name, t, **kw):
            self.names.append(name)
            return inner(name, t, **kw)

        consts._upload = counted

    def take(self) -> list[str]:
        names, self.names = self.names, []
        return names


def _composer(ctx):
    dims = [0, 0]
    dims[1 - ctx.sp], dims[ctx.sp] = 1, 0  # shards along dim 0, the mesh's TP rows along dim 1, as drive1890.py
    return ttnn.ConcatMesh2dToTensor(ctx.mesh, dims=dims, mesh_shape=tuple(ctx.mesh.shape))


def read(ctx, t) -> np.ndarray:
    """Every device's copy, [shards, TP rows (x heads), ...]: float32 of a bf16 tensor, the words (int64) otherwise."""
    host = ttnn.to_torch(t, mesh_composer=_composer(ctx))
    if host.is_floating_point():
        return host.float().contiguous().numpy()
    return host.contiguous().numpy().astype(np.int64) & 0xFFFFFFFF


def read_constants(ctx, consts) -> dict:
    return {k: read(ctx, t) for k, t in consts.tensors.items()}


def addresses(consts) -> dict:
    return {k: int(t.buffer_address()) for k, t in consts.tensors.items()}


def read_mask(ctx, mask) -> dict:
    """A device mask packed as 1890 saved it (np.packbits of != 0 along the K block axis), and its counts."""
    host = ttnn.to_torch(mask, mesh_composer=_composer(ctx))
    x = (host.float() if host.is_floating_point() else host).contiguous().numpy()
    kept = x != 0
    return {
        "bits": np.packbits(kept, axis=-1),
        "words": int(x.size),
        "ones": int(kept.sum()),
        "not_0_or_1": int((kept & (x != 1)).sum()),
        "address": int(mask.buffer_address()),
        "per_device": list(mask.shape),
    }


def free(*tensors) -> None:
    for t in tensors:
        try:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        except Exception:  # noqa: BLE001
            pass


def _req(request) -> list | None:
    if request is None:
        return None
    logical_n, (policy, what) = request
    return [logical_n, policy, what if policy == "prefix" else f"{len(what)} blocks"]


def part_a(ctx) -> None:
    fx, geo = ctx.fx, ctx.fx.geo
    consts = ctx.constants()
    log = ctx.log
    captured = sum(bool(t.trace_captured) for t in live_tracers())
    row("A.build", consts._trusted and not consts.tensors, trusted=consts._trusted, captured_tracers=captured,
        padded=list(consts.padded), rule=list(consts.rule))
    reads: dict[int, dict] = {}
    addrs: dict[int, dict] = {}
    steps = fx.steps()
    before = None  # the host constants of the request the device holds
    for i, (label, blocks, sink_tokens, arm) in enumerate(steps):
        cell = f"A.{i} {label}"
        why = stopped()
        if why:
            row(cell, False, skipped=why)
            continue
        try:
            first = not consts.tensors
            host = fx.expect(blocks, sink_tokens)
            same = consts._request == fx.request(blocks, sink_tokens)
            same_vectors = before is not None and all(np.array_equal(before[k], host[k]) for k in VECTORS)
            want = want_uploads(consts._trusted, first, same, same_vectors)
            consts.set(geo, sink_tokens, blocks)
            before = host
            names = log.take()
            dev, addr = read_constants(ctx, consts), addresses(consts)
            reads[i], addrs[i] = dev, addr
            if ctx.addr0 is None:
                ctx.addr0 = addr
            cmp = compare_constants(dev, host, fx.saved_constants(arm) if arm else None)
            row(
                cell,
                names == want and clean(cmp) and addr == ctx.addr0,
                request=_req(consts._request),
                uploads=names,
                uploads_expected=want,
                uploads_as_expected=names == want,
                differ_from_host=nonzero(cmp["host"]),
                differ_from_1890=(nonzero(cmp["saved"]) if arm else None),
                arm_1890=arm,
                missing=cmp["missing"],
                extra=cmp["extra"],
                addresses_kept=addr == ctx.addr0,
                cells=int(sum(v.size for v in dev.values())),
            )
        except Exception as e:  # noqa: BLE001
            log.take()
            row(cell, False, error=err(e))
    # A request that comes back (S after T, S after sinks off, the prefix after sinks off) reads as at its first set.
    seen: dict[tuple, int] = {}
    pairs, changed = 0, []
    for i, (label, blocks, sink_tokens, _) in enumerate(steps):
        if i not in reads:
            continue
        j = seen.setdefault(fx.request(blocks, sink_tokens), i)
        if j != i:
            pairs += 1
            changed += [f"{i} {label}: {k}" for k in reads[j] if not same_bits(reads[j][k], reads[i].get(k))]
    row("A.same request, same bits", len(reads) == len(steps) and pairs > 0 and not changed, steps_read=len(reads),
        steps=len(steps), returns=pairs, tensors_changed=changed)
    # The empty set and sinks off are two requests with the same constants.
    off = [i for i, s in enumerate(steps) if i in reads and (s[1], s[2]) in (((), fx.sink_tokens), (None, 0))]
    differ = [f"{i}: {k}" for i in off[1:] for k in reads[off[0]] if not same_bits(reads[off[0]][k], reads[i].get(k))]
    row("A.empty set equals sinks off", len(off) >= 2 and not differ, steps=off, tensors_changed=differ)
    moved = sorted(i for i, a in addrs.items() if a != ctx.addr0)
    row("A.addresses", bool(addrs) and not moved, steps_read=len(addrs), steps_with_another_address=moved,
        addresses=ctx.addr0)

    # Sets that must be refused (ValueError) before any upload: nothing on the device and nothing held may change.
    for label, blocks in fx.bad_sets():
        cell = f"A.refuse {label}"
        why = stopped()
        if why:
            row(cell, False, skipped=why)
            continue
        try:
            ref_dev, ref_addr = read_constants(ctx, consts), addresses(consts)
            ref_req, ref_vec = consts._request, consts._vectors
            raised = None
            try:
                consts.set(geo, fx.sink_tokens, blocks)
            except ValueError as e:
                raised = str(e)[:160]
            names = log.take()
            dev = read_constants(ctx, consts)
            changed = [k for k in ref_dev if not same_bits(ref_dev[k], dev.get(k))]
            kept = consts._request == ref_req and consts._vectors is ref_vec
            row(cell, raised is not None and not names and kept and not changed and addresses(consts) == ref_addr,
                raised=raised, uploads=names, request_kept=kept, tensors_changed=changed,
                addresses_kept=addresses(consts) == ref_addr)
            if raised is None:  # it was taken: back to the prefix for the next check
                consts.set(geo, fx.sink_tokens)
                log.take()
        except Exception as e:  # noqa: BLE001
            log.take()
            row(cell, False, error=err(e))


def part_b(ctx) -> None:
    fx, geo, mesh = ctx.fx, ctx.fx.geo, ctx.mesh
    consts = ctx.constants()
    try:
        ccl, ccl_error = ctx.ccl(), None
    except Exception as e:  # noqa: BLE001  the route program does not use it
        ccl, ccl_error = None, err(e)
    pre = ctx.pre = spm.SolPrepass(mesh_device=mesh, ccl_manager=ccl, sp_axis=ctx.sp, tau=fx.tau)

    # 1890's device means, as the pool program and the K gather leave them: per device q_bar [1, 14, nb_pad, 128]
    # (its shard, its 14 heads) and kc [1, 14, 8 * nb_pad, 128] (every shard's blocks, its 14 heads), bf16 tiles.
    qb_bits, kc_bits = fx.load("v6", "qbar.u16.npy"), fx.load("v6", "kc.u16.npy")
    up = dict(device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    q_bar = ctx.q_bar = from_torch(torch.from_numpy(bf16_floats(qb_bits)), mesh_axes=[ctx.sp, ctx.tp, None, None], **up)
    kc = ctx.kc = from_torch(torch.from_numpy(bf16_floats(kc_bits))[None], mesh_axes=[None, ctx.tp, None, None], **up)
    got_q, exact_q = bf16_bits(read(ctx, q_bar))
    got_k, exact_k = bf16_bits(read(ctx, kc))
    dq, dk = int((got_q != qb_bits).sum()), int((got_k != kc_bits[None]).sum())
    r90 = fx.route["v6"]
    as_1890 = list(q_bar.shape) == r90["qbar"]["per_device_shape"] and list(kc.shape) == r90["kc"]["per_device_shape"]
    row("B.means on the device", dq == 0 and dk == 0 and exact_q and exact_k and as_1890,
        qbar_values_differ=dq, kc_values_differ=dk, qbar_per_device=list(q_bar.shape), kc_per_device=list(kc.shape),
        dtype=str(q_bar.dtype), layout=str(q_bar.layout), shapes_as_1890=as_1890, ccl_manager_error=ccl_error)

    progs = []

    def run(blocks) -> tuple[dict, list[str]]:
        consts.set(geo, fx.sink_tokens, blocks)
        names = ctx.log.take()
        pre.prepare(geo, fx.scale, consts)  # what the attention's set_sol_request does for a layer
        mask = pre._run_route(q_bar, kc)
        ttnn.synchronize_device(mesh)
        m = read_mask(ctx, mask)
        ttnn.deallocate(mask)
        progs.append(pre._state["route_prog"])
        return m, names

    def against(m, arm) -> dict:
        saved = fx.load(arm, "mask.bits.npy")
        return {
            "words_differ_from_1890": bits_differ(m["bits"], saved),
            "packed_bytes_differ": int((m["bits"] != saved).sum()),
            "arm_1890": arm,
            "ones": m["ones"],
            "ones_1890": fx.route[arm]["mask"]["ones"],
            "words": m["words"],
            "not_0_or_1": m["not_0_or_1"],
            "per_device": m["per_device"],
        }

    for cell, blocks, arm, key in (("B.prefix", None, "v6", "prefix"), ("B.S", fx.S, "v6s", "S"), ("B.prefix again", None, "v6", "again")):
        why = stopped()
        if why:
            row(cell, False, skipped=why)
            continue
        try:
            m, names = run(blocks)
            d = against(m, arm)
            ok = d["words_differ_from_1890"] == 0 and d["not_0_or_1"] == 0
            if key == "S" and "prefix" in ctx.masks:
                d["words_differ_from_the_prefix_mask"] = bits_differ(m["bits"], ctx.masks["prefix"])
                d["as_1890_measured"] = d["words_differ_from_the_prefix_mask"] == DELTA_1890
                d["unit"] = WORD
            if key == "again":
                d["equals_the_first_prefix_mask"] = same_bits(m["bits"], ctx.masks.get("prefix"))
                ok = ok and d["equals_the_first_prefix_mask"]
            else:
                ctx.masks[key] = m["bits"]
            row(cell, ok, uploads=names, **d)
        except Exception as e:  # noqa: BLE001
            ctx.log.take()
            row(cell, False, error=err(e))
    same_prog = len(progs) > 1 and all(p is progs[0] for p in progs)
    addr = addresses(consts)
    row("B.state", same_prog and (ctx.addr0 is None or addr == ctx.addr0), route_runs=len(progs),
        one_route_program=same_prog, constant_addresses_as_part_A=(None if ctx.addr0 is None else addr == ctx.addr0),
        route_units=pre.route_units, trusted=consts._trusted)


def part_c(ctx) -> None:
    fx, geo, mesh = ctx.fx, ctx.fx.geo, ctx.mesh
    consts = ctx.constants()
    # The attention builds SolPrepass(mesh_device, ccl_manager, sp_axis, tau): mask_reuse 1, which holds nothing.
    # mask_reuse 3 is the same pre-pass with the hold on.
    hold = spm.SolPrepass(mesh_device=mesh, ccl_manager=ctx.ccl(), sp_axis=ctx.sp, tau=fx.tau, mask_reuse=3)
    zeros = torch.zeros(SHARDS, HEADS_DEV, geo.rows, DIM)  # no score passes the threshold: the mask is mask0
    up = dict(device=mesh, dtype=ttnn.bfloat16, mesh_axes=[ctx.sp, None, None, None], layout=ttnn.TILE_LAYOUT)
    q, k, v = (from_torch(zeros, **up) for _ in range(3))
    masks = []

    def snap(at: str, returned=None) -> dict:
        held = hold._held_mask
        live = held is not None and held.is_allocated()
        s = {"at": at, "held": None if held is None else ("allocated" if live else "freed"),
             "held_address": int(held.buffer_address()) if live else None, "reuse_left": hold._reuse_left,
             "last_mask_reused": hold.last_mask_reused}
        if returned is not None:
            s["returned_is_held"] = returned is held
        return s

    def call() -> tuple:
        mask = hold(q, k, v, scale=fx.scale, pooled=False)["block_mask"]
        ttnn.synchronize_device(mesh)
        masks.append(mask)
        return mask

    try:
        consts.set(geo, fx.sink_tokens)
        hold.prepare(geo, fx.scale, consts)
        ctx.log.take()
        s0 = snap("prepared for the prefix request")
        m1 = call()
        s1, r1 = snap("call 1", m1), read_mask(ctx, m1)
        m2 = call()
        s2, r2 = snap("call 2", m2), read_mask(ctx, m2)
        # The request changes: the transformer sets the shared constants once, each layer's attention calls prepare.
        consts.set(geo, fx.sink_tokens, fx.S)
        names = ctx.log.take()
        hold.prepare(geo, fx.scale, consts)
        s3 = snap("after constants.set(S) and prepare")
        free(m1)  # the attention frees the mask it was given
        m3 = call()
        s4, r3 = snap("call 3", m3), read_mask(ctx, m3)
        ok = (
            hold.mask_reuse == 3
            and (s0["held"], s0["reuse_left"]) == (None, 0)
            and (s1["held"], s1["reuse_left"], s1["last_mask_reused"], s1["returned_is_held"]) == ("allocated", 2, False, True)
            and (s2["held"], s2["reuse_left"], s2["last_mask_reused"]) == ("allocated", 1, True)
            and m2 is m1
            and (s3["held"], s3["reuse_left"]) == (None, 0)
            and (s4["held"], s4["reuse_left"], s4["last_mask_reused"], s4["returned_is_held"]) == ("allocated", 2, False, True)
            and m3 is not m1
        )
        row("C.hold", ok, mask_reuse=hold.mask_reuse, call_2_returned_the_held_mask=m2 is m1,
            call_3_routed_afresh=m3 is not m1, uploads_at_the_change=names, states=[s0, s1, s2, s3, s4])
        p_bits, s_bits = fx.no_hit_bits(None), fx.no_hit_bits(fx.S)
        d = {
            "call_1_differs_from_the_prefix_no_hit_mask": bits_differ(r1["bits"], p_bits),
            "call_2_differs_from_call_1": bits_differ(r2["bits"], r1["bits"]),
            "call_3_differs_from_the_S_no_hit_mask": bits_differ(r3["bits"], s_bits),
        }
        row("C.masks", not any(d.values()), **d, call_3_differs_from_call_1=bits_differ(r3["bits"], r1["bits"]),
            host_no_hit_masks_differ=bits_differ(p_bits, s_bits), ones=[r1["ones"], r2["ones"], r3["ones"]],
            inputs="q, k, v all zero", unit=WORD)
    finally:
        free(*masks, q, k, v)
        try:
            hold._release_state()
        except Exception:  # noqa: BLE001
            pass


def part_d(ctx) -> None:
    if not TRACE:
        row("D.trace", True, skipped="T1897_TRACE is not 1")
        return
    if ctx.pre is None or ctx.q_bar is None or ctx.kc is None or not {"prefix", "S"} <= set(ctx.masks):
        raise RuntimeError("part B left no pre-pass, means or masks to replay against")
    fx, geo, mesh, consts, pre = ctx.fx, ctx.fx.geo, ctx.mesh, ctx.consts, ctx.pre
    consts.set(geo, fx.sink_tokens)
    pre.prepare(geo, fx.scale, consts)
    ctx.log.take()
    addr0 = addresses(consts)
    tracer = Tracer(lambda qb, kc: pre._run_route(qb, kc), device=mesh)
    out = late = None
    try:
        out = tracer(ctx.q_bar, ctx.kc)  # the tracer's prep run, the capture and one execution
        ttnn.synchronize_device(mesh)
        m = read_mask(ctx, out)
        differ, d90 = bits_differ(m["bits"], ctx.masks["prefix"]), bits_differ(m["bits"], fx.load("v6", "mask.bits.npy"))
        row("D.capture under the prefix", differ == 0 and d90 == 0 and tracer.trace_captured,
            words_differ_from_part_B=differ, words_differ_from_1890=d90, trace_captured=tracer.trace_captured,
            captures=tracer.capture_count, trusted=consts._trusted, output_per_device=m["per_device"])
        for cell, blocks, key, arm in (
            ("D.replay after set(S)", fx.S, "S", "v6s"),
            ("D.replay after set(prefix)", None, "prefix", "v6"),
        ):
            consts.set(geo, fx.sink_tokens, blocks)
            names = ctx.log.take()
            pre.prepare(geo, fx.scale, consts)
            again = tracer(ctx.q_bar, ctx.kc)
            ttnn.synchronize_device(mesh)
            r = read_mask(ctx, again)
            differ, d90 = bits_differ(r["bits"], ctx.masks[key]), bits_differ(r["bits"], fx.load(arm, "mask.bits.npy"))
            kept = addresses(consts) == addr0
            row(cell, differ == 0 and d90 == 0 and again is out and r["address"] == m["address"] and kept,
                words_differ_from_part_B=differ, words_differ_from_1890=d90, arm_1890=arm, uploads=names,
                trusted=consts._trusted, same_output_tensor=again is out,
                output_address_kept=r["address"] == m["address"], constant_addresses_kept=kept,
                replays=tracer.replay_count)
        # _trusted is read once, when a SolRouteConstants is built: the set above was built before the capture.
        # One built now, with the trace live, is the untrusted case: every set() rewrites it.
        late = spm.SolRouteConstants(mesh, ctx.sp, geo)
        late_log = UploadLog(late)
        uploads = []
        for blocks in (None, None, fx.S, fx.S):
            late.set(geo, fx.sink_tokens, blocks)
            uploads.append(late_log.take())
        cmp = compare_constants(read_constants(ctx, late), fx.expect(fx.S))
        row("D.constants built after the capture",
            late._trusted is False and uploads == [FIRST, REWRITE, REWRITE, REWRITE] and clean(cmp),
            trusted=late._trusted, sets=["prefix", "prefix", "S", "S"], uploads_per_set=[len(u) for u in uploads],
            uploaded_at_a_repeated_set=uploads[1], differ_from_host=nonzero(cmp["host"]))
    finally:
        try:
            tracer.release_trace()
        except Exception as e:  # noqa: BLE001
            row("D.release", False, error=err(e))
        free(out, *(late.tensors.values() if late is not None else ()))


def part_e(cell: str) -> None:
    """sha256 of the build's libraries this process mapped (/proc/self/maps), each file once."""
    paths = set()
    with open("/proc/self/maps") as f:
        for line in f:
            fields = line.split(None, 5)
            if len(fields) == 6 and fields[5].startswith("/"):
                p = fields[5].strip()
                if "build_Release/lib" in p or "_ttnn" in p:
                    paths.add(p)
    new = {}
    for p in sorted(paths - set(LIBS)):
        try:
            new[p] = sha_file(p)
        except OSError as e:
            new[p] = f"unreadable ({type(e).__name__})"
        sys.stdout.write(f"\nLIB {new[p]} {p}\n")
    sys.stdout.flush()
    LIBS.update(new)
    if new or cell == "E.libs":
        row(cell, bool(LIBS) and not any(v.startswith("unreadable") for v in new.values()), libs=new)


def part_sources() -> None:
    files = {"sol_prepass.py": spm.__file__, "fix1897.py": __file__}
    row("E.sources", True, commit=os.environ.get("T1897_SHA"), sha256={k: sha_file(p) for k, p in files.items()},
        sol_prepass=spm.__file__)


def load_fixture() -> Fixture | None:
    fx = Fixture()
    d = fx.details()
    row("fixture", d.pop("ok"), **d)
    return fx


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [pytest.param((4, 8), 1, 0, 2, DEVICE_PARAMS, ttnn.Topology.Ring, False, id="4x8sp1tp0nl2_ring_is_fsdp0")],
    indirect=["mesh_device", "device_params"],
)
def test_t1897(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp):
    signal.signal(signal.SIGTERM, _on_term)
    ctx = None
    try:
        row("start", tuple(mesh_device.shape) == (4, 8), mesh=list(mesh_device.shape), sp_axis=sp_axis, tp_axis=tp_axis,
            num_links=num_links, trace_part=TRACE)
        part("E.libs", part_e, "E.libs")
        part("E.sources", part_sources)
        fx = part("fixture", load_fixture)
        if fx is not None:
            ctx = Ctx(mesh_device, sp_axis, tp_axis, num_links, topology, fx)
            for cell, fn in (("A", part_a), ("B", part_b), ("C", part_c), ("D", part_d)):
                part(cell, fn, ctx)
        part("E.libs after the parts", part_e, "E.libs after the parts")
    finally:
        if ctx is not None:
            free(ctx.q_bar, ctx.kc, *(ctx.consts.tensors.values() if ctx.consts is not None else ()))
        bad = [r["cell"] for r in ROWS if not r["ok"]]
        row("end", not bad, rows=len(ROWS), not_ok=bad, stopped=stopped())
