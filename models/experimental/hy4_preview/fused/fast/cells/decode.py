# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``decode``: the fused DECODE model of a tree (6 layers) built in the window, a fixed run of decode passes
with the draft tail, its outputs against the switch-off build's IN EVERY BIT, and the pass's time.

It is the dec line's "cost" job (``fused/model/tests/test_shape_cost.py``) made resident: the model is built by that
test's own ``build``, warmed by its two passes at the AgentX contexts, and every layout's pass is that test's
``one_pass`` and ``time_pass``; the test file is the WINDOW's tree's (a window of this cell runs the candidate's own
Python: ``client.py --tree --form <file>``; the form is the environment the job gives the test: what the model and
the test read at import).

A variant is
    switches   ``--opt "switches=HY4_X=1;HY4_Y=2"``: environment set for the build only (what the model reads when it
               is BUILT; a switch read at import belongs in the form, i.e. another window)
    kernels    the tree's kernel sources as they are NOW (``fused/*/kernels/**``; NOT the zero-fill micro-op's, which
               includes files of its own tree by relative paths and stays where it is): copied to a
               snapshot named by their content; every module global of the model that names a path inside the tree's
               ``fused`` directory is pointed at the snapshot for the build, and the build runs with the snapshot as
               cwd (the relative kernel names)
The REFERENCE is the same Python with every switch off and the kernels of the tree's git HEAD (a snapshot made from
``git archive HEAD``): built once, its outputs kept (in the window and under ``fast-snap/refs/``, keyed by the
Python's hash, the form, HEAD's kernels and the run).

Outputs of a run, all compared (integers as they are, tensors in every bit): the two warm passes' token ids; per
layout and pass ``decode_blocks``' (accepted, tokens, next drafts), ``read_drafts``, ``read_draft_steps``,
``read_selection`` and ``read_hidden`` (the rows' hidden state behind the last layer), ``status`` (empty).
Time: per layout the least of 3 x ``time_pass(replays)`` ms, as the cost job logs it.

What stays resident between builds: what ``memo`` wraps (the expert streams ``layer_mlp.program.load_streams``
loads, the checkpoint tensors read from safetensors); everything else of a model goes when it is released.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import weakref
from pathlib import Path

import torch

import ttnn

from .. import core

FUSED = "models/experimental/hy4_preview/fused"
PKG = "models.experimental.hy4_preview.fused"


def tree() -> str:
    return os.path.realpath(os.environ["HY4_KTREE"])


class Decode:
    name = "decode"
    profile = "mesh:decode"
    kind = "cwd"
    bundle = (f"{FUSED}/*/kernels/**/*",)
    defaults = dict(layouts="4,4+4", passes=2, replays=20, switches="", profile=0, memo=1, save="")
    H = None

    @classmethod
    def helper(cls):
        if cls.H is None:
            cls.H = core.load_helper("hy4_fast_decode_helper", f"{tree()}/{FUSED}/model/tests/test_shape_cost.py")
        return cls.H

    @classmethod
    def mesh_params(cls):
        """``test_shape_cost.galaxy``'s device parameters."""
        H = cls.helper()
        from models.experimental.hy4_preview.tt import prefill_bridge as pb

        return dict(pb.device_params(), trace_region_size=H.TRACE_REGION, worker_l1_size=H.MP.worker_l1_size(H.RING))

    @staticmethod
    def parse(opts: dict) -> dict:
        out = dict(Decode.defaults)
        out.update(opts)
        out["layouts"] = [tuple(int(w) for w in one.split("+")) for one in str(out["layouts"]).split(",") if one]
        for key in ("passes", "replays", "profile", "memo"):
            out[key] = int(out[key])
        out["switches"] = dict(kv.split("=", 1) for kv in str(out["switches"]).split(";") if kv)
        return out

    def __init__(self):
        self.memo = {}
        self.refs = {}
        self.rebased = []
        self.wrapped = False
        self.imported = False

    def resident_sig(self):
        return len(self.memo)

    def setup(self, session, opts):
        self.helper()
        if opts["memo"] and not self.wrapped:
            self._wrap()
        if not self.imported:
            # every module beside a kernels directory is imported NOW: a module first imported inside a build would
            # name its kernels in the tree, not in the snapshot the build was pointed at
            import importlib

            self.imported = True
            base = Path(tree()) / FUSED
            for kernels in sorted(base.glob("*/kernels")):
                for py in sorted(kernels.parent.glob("*.py")):
                    if py.name != "__init__.py":
                        importlib.import_module(f"{PKG}.{kernels.parent.name}.{py.stem}")

    def teardown(self):
        self.memo.clear()
        gc.collect()

    # ------------------------------------------------------------------------------------------ resident weights
    def _wrap(self):
        """Memoize the loaders whose result depends on their arguments alone (files on the disk): the expert streams
        on the device, the checkpoint's tensors on the host."""
        import importlib

        self.wrapped = True
        memo = self.memo
        M = importlib.import_module(f"{PKG}.layer_mlp.program")
        PP = importlib.import_module(f"{PKG}.projections.prepare")
        load, tensors = M.load_streams, PP.checkpoint_tensors

        def load_streams(mesh, *args, **kwargs):
            key = ("streams", repr(args), repr(sorted(kwargs.items())))
            held = memo.get(key)
            if held is None or not all(t.is_allocated() for t in _tensors(held)):
                held = memo[key] = load(mesh, *args, **kwargs)
            return held

        def checkpoint_tensors(names, *args, **kwargs):
            key = ("checkpoint", tuple(names), repr(args), repr(sorted(kwargs.items())))
            if key not in memo:
                memo[key] = tensors(names, *args, **kwargs)
            return [t.clone() for t in memo[key]] if isinstance(memo[key], (list, tuple)) else memo[key]

        M.load_streams, PP.checkpoint_tensors = load_streams, checkpoint_tensors

        # LayerWeights.fused_index_query (a [6144, 2048] x [2048, 4096] product in float64) is taken again for every
        # chip of every group of a full layer: 297 products a 6-layer build, most of its time. It depends on q_a and
        # idx_q alone: one product a content (the tensors' digests are kept on the tensor objects).
        LW = importlib.import_module(f"{PKG}.projections.layout").LayerWeights
        product = LW.fused_index_query

        def digest_of(t):
            d = getattr(t, "_hy4_fast_digest", None)
            if d is None:
                d = hashlib.blake2b(t.detach().contiguous().numpy().tobytes(), digest_size=16).hexdigest()
                try:
                    t._hy4_fast_digest = d
                except Exception:  # noqa: BLE001
                    pass
            return d

        def fused_index_query(lw):
            key = ("index query", digest_of(lw.q_a), digest_of(lw.idx_q))
            if key not in memo:
                memo[key] = product(lw)
            return memo[key]

        LW.fused_index_query = fused_index_query

    # ------------------------------------------------------------------------------------------ kernels
    def _rebase(self, snap: str):
        """Every module global of the model that is a path inside the tree's fused directory (or the zero-fill op's)
        -> the same path inside ``snap``. Returns how many were moved."""
        self._restore()
        for mod, attr, value in list(self._path_globals(snap)):
            self.rebased.append((mod, attr, value))
            setattr(mod, attr, type(value)(snap + str(value)[len(tree()) :]))
        return len(self.rebased)

    def _path_globals(self, snap):
        """(module, name, value) of every module global that is a path inside the tree's fused directory and has a
        twin in ``snap`` (none when ``snap`` is the tree itself: the cold twin)."""
        root = f"{tree()}/{FUSED}"
        if os.path.realpath(snap) == tree():
            return
        for name, mod in list(sys.modules.items()):
            if mod is None or not name.startswith("models."):
                continue
            for attr, value in list(vars(mod).items()):
                text = str(value) if isinstance(value, (str, Path)) else None
                if text and text.startswith(root) and os.path.exists(snap + text[len(tree()) :]):
                    yield mod, attr, value

    def _restore(self):
        for mod, attr, value in self.rebased:
            setattr(mod, attr, value)
        self.rebased = []

    def _head_snapshot(self):
        """The bundle's files as the tree's git HEAD has them, as a snapshot."""
        with tempfile.TemporaryDirectory(prefix="hy4fast_head_") as tmp:
            archive = subprocess.run(
                ["git", "-C", tree(), "archive", "HEAD", "--", FUSED], check=True, stdout=subprocess.PIPE
            )
            subprocess.run(["tar", "-x", "-C", tmp], input=archive.stdout, check=True)
            return core.Candidate(tmp, self.bundle)

    # ------------------------------------------------------------------------------------------ one build, one run
    def _run(self, session, snap, switches, opts, timed, result, tag):
        """Build the model from the kernels in ``snap`` with ``switches``, run the fixed passes, release it. Returns
        (outputs: a flat list of (name, value), ms a layout, seconds: build / warm / passes)."""
        H, mesh = self.helper(), session.device
        saved = {k: os.environ.get(k) for k in switches}
        moved = self._rebase(snap)
        os.environ.update(switches)
        here = os.getcwd()
        os.chdir(snap)
        model, out, ms, sec, decode_blocks, fn, value = None, [], {}, {}, None, None, None
        try:
            t0 = time.perf_counter()
            if opts["profile"]:
                import cProfile
                import io
                import pstats

                prof = cProfile.Profile()
                try:
                    model = prof.runcall(H.build, mesh)
                finally:
                    text = io.StringIO()
                    pstats.Stats(prof, stream=text).sort_stats("cumulative").print_stats(60)
                    lines = [
                        ln[:150]
                        for ln in text.getvalue().split("\n")
                        if "fused" in ln or "ttnn" in ln or "torch" in ln or "safetensors" in ln or "cumulative" in ln
                    ]
                    print(f"[fast] the build's profile ({tag}):\n" + "\n".join(lines[:60]), flush=True)
            else:
                model = H.build(mesh)
            sec["build"] = time.perf_counter() - t0
            feeds = [H.TD.golden_of(3000)["input_ids"][37 * r :] for r in range(H.ROWS)]
            contexts = list(H.CONTEXTS)
            assert len(contexts) == H.ROWS, "the form must give HY4_SHAPE_CONTEXTS (the cost job's: agentx)"
            t0 = time.perf_counter()
            if not core.MOCK:
                H.random_keys(model)
            if model.draft_block is not None:
                model.set_draft_starts([max(c - 80, 0) for c in contexts])
            for k in range(
                2
            ):  # (the cost test's two passes at the contexts: the first compiles, the second is captured)
                for r in range(H.ROWS):
                    model.bind_row(r, contexts[r] + k)
                ids = model.step([feeds[r][k] for r in range(H.ROWS)], [contexts[r] + k for r in range(H.ROWS)])
                out.append((f"warm pass {k}: ids", list(ids) if ids is not None else None))
            sec["warm"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            taken = []
            decode_blocks = model.decode_blocks
            model.decode_blocks = lambda blocks: (taken.append(decode_blocks(blocks)), taken[-1])[1]
            for layout in opts["layouts"]:
                name = "+".join(map(str, layout))
                for p in range(opts["passes"]):
                    bases = [c + 2 + 8 * p for c in contexts]
                    del taken[:]
                    H.one_pass(model, feeds, layout, False, bases, contexts)
                    if core.MOCK:
                        continue
                    where = f"layout {name} pass {p}"
                    out.append((f"{where}: decode_blocks", json.loads(json.dumps(taken))))
                    for what in ("read_drafts", "read_draft_steps", "read_selection", "read_hidden"):
                        fn = getattr(model, what, None)
                        if fn is None:
                            continue
                        try:
                            value = fn()
                        except Exception as e:  # noqa: BLE001 (a read this build does not keep: said, not compared)
                            value = f"not readable: {type(e).__name__}"
                        out.append((f"{where}: {what}", value))
                    out.append((f"{where}: status", dict(model.status())))
                if timed and not core.MOCK:
                    ms[name] = min(model.time_pass(opts["replays"]) for _ in range(3))
                    out.append((f"layout {name}: status after the timed replays", dict(model.status())))
            sec["passes"] = time.perf_counter() - t0
        finally:
            t0 = time.perf_counter()
            os.chdir(here)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            sec["late"] = sum(1 for _ in self._path_globals(snap))  # (paths still in the tree: imported in the build)
            self._restore()
            if model is not None:
                try:
                    model.close()
                except Exception as e:  # noqa: BLE001
                    result.note(f"{tag}: close: {str(e)[:300]}")
            # (nothing of this frame may hold the model when it is collected: a model that lives on keeps its L1
            # tensors, and the next build's programs then clash with them)
            alive = weakref.ref(model) if model is not None else (lambda: None)
            model = decode_blocks = fn = value = None  # (fn: the last bound method of the reads' loop held the model)
            # merges/topk_merge.py keeps every windowed hub merge of the process in WIN_HUBS (counters for a test's
            # statistics): they hold L1 tensors of the released model; a cold job starts with the list empty
            hubs = getattr(sys.modules.get(f"{PKG}.merges.topk_merge"), "WIN_HUBS", None)
            if hubs is not None:
                del hubs[:]
            gc.collect()
            ttnn.synchronize_device(mesh)
            sec["l1_left"] = int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank)
            if sec["l1_left"]:
                _holders(tag)
                still = alive()
                if still is not None:  # (who holds the model itself: types and a few words of each referrer)
                    who = [
                        f"{type(r).__name__}: {repr(r)[:160]}"
                        for r in gc.get_referrers(still)
                        if r is not sys._getframe()
                    ]
                    print(f"[fast] {tag}: the model object is still alive, held by {who[:8]}", flush=True)
                    still = who = None
            sec["release"] = time.perf_counter() - t0
        result.note(
            f"{tag}: {moved} path globals on the snapshot; build {sec.get('build', 0):.1f} s, warm passes "
            f"{sec.get('warm', 0):.1f} s, the run {sec.get('passes', 0):.1f} s, release {sec.get('release', 0):.1f} s "
            f"(L1 still allocated a bank: {sec.get('l1_left')} B)"
            + ("; ms a pass " + ", ".join(f"{k}: {v:.3f}" for k, v in ms.items()) if ms else "")
        )
        late = sec.get("late", 0)
        assert not late, f"{tag}: {late} modules with paths into the tree were imported during the build (ask again)"
        if os.path.realpath(snap) != tree():  # (the cold twin builds once: its process ends with the model)
            assert not sec.get(
                "l1_left"
            ), f"{tag}: the released model left {sec['l1_left']} B a bank allocated in L1 (the log names holders)"
        return out, ms, sec

    def run(self, session, candidate, mode, opts, scope, result):
        assert candidate.root == tree(), f"the window's tree is {tree()}: ask with --tree and --root {candidate.root}"
        timed = mode in ("perf", "both")
        head = self._head_snapshot()
        form = sorted(
            (k, v)
            for k, v in os.environ.items()
            if k.startswith("HY4_") and not k.startswith("HY4_FAST_") and k != "HY4_KTREE"
        )
        spec = dict(
            layouts=opts["layouts"],
            passes=opts["passes"],
            py=os.environ.get("HY4_FAST_PY", ""),
            form=form,
            head=head.sha,
        )
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]
        path = os.path.join(core.SNAP, "refs", f"decode_{key}.pt")
        ref = self.refs.get(key)
        if ref is None and os.path.exists(path) and not core.MOCK:
            ref = self.refs[key] = torch.load(path)
            result.note(f"reference: taken from {path}")
        if ref is None:
            ref, ref_ms, _ = self._run(
                session, head.snap, {}, opts, timed, result, "reference (switches off, HEAD's kernels)"
            )
            if not core.MOCK:
                self.refs[key] = ref
                os.makedirs(os.path.dirname(path), exist_ok=True)
                torch.save(ref, path)
                result.extra["reference_ms"] = ref_ms
        gc.collect()
        got, ms, sec = self._run(
            session, candidate.snap, opts["switches"], opts, timed, result, f"variant {opts['switches'] or 'none'}"
        )
        gc.collect()
        result.build_s.update({k: round(v, 2) for k, v in sec.items()})
        result.extra["kernels"] = dict(candidate=candidate.sha[:16], head=head.sha[:16], same=candidate.sha == head.sha)
        if core.MOCK:
            return
        if opts["save"]:  # (the variant's outputs as a file, for cmp_decode.py against a cold job's)
            os.makedirs(os.path.dirname(opts["save"]), exist_ok=True)
            torch.save(
                {"out": got, "ms": ms, "sec": sec, "switches": opts["switches"], "reference": path}, opts["save"]
            )
        assert [n for n, _ in ref] == [n for n, _ in got], "the run's outputs are not the reference's list"
        for (name, want), (_, value) in zip(ref, got):
            if isinstance(want, torch.Tensor) and isinstance(value, torch.Tensor):
                result.check(core.compare(core.Ref(name, want), value, "decode"))
            else:
                same = _plain(want) == _plain(value)
                line = f"decode {name}: {'equal' if same else f'DIFFERS: want {str(_plain(want))[:300]}, got {str(_plain(value))[:300]}'}"
                result.check(dict(name=name, tag="decode", equal=same, n=0 if same else 1, of=1, line=line))
        if ms:
            result.times = dict(
                metric=sum(ms.values()),
                samples=[],
                per={k: dict(median=v, min=v, max=v, samples=[v]) for k, v in ms.items()},
            )
            result.extra["ms"] = ms


def _tensors(value):
    if isinstance(value, ttnn.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _tensors(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _tensors(v)


def _plain(value):
    """A value as plain Python for comparison (a tensor nested in a list: its bit patterns' digest)."""
    if isinstance(value, torch.Tensor):
        return core.digest(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return value


def _holders(tag, limit=14):
    """A diagnosis: device tensors in L1 that the model's modules still reach through their globals after a release."""
    seen, found = set(), []

    def walk(value, path, depth):
        if id(value) in seen or depth > 6 or len(found) >= limit:
            return
        seen.add(id(value))
        if isinstance(value, ttnn.Tensor):
            try:
                if value.is_allocated() and value.memory_config().buffer_type == ttnn.BufferType.L1:
                    found.append(f"{path}: {list(value.shape)} {value.dtype}")
            except Exception:  # noqa: BLE001
                pass
            return
        if isinstance(value, dict):
            for k, v in list(value.items())[:4000]:
                walk(v, f"{path}[{str(k)[:40]}]", depth + 1)
        elif isinstance(value, (list, tuple, set)):
            for n, v in enumerate(list(value)[:4000]):
                walk(v, f"{path}[{n}]", depth + 1)
        elif hasattr(value, "__dict__") and not isinstance(value, type(sys)):
            walk(vars(value), path + ".", depth + 1)

    for name, mod in list(sys.modules.items()):
        if mod is not None and (name.startswith("models.") or name.startswith("hy4_fast")):
            walk(dict(vars(mod)), name, 0)
    print(f"[fast] {tag}: L1 tensors still reachable from module globals: {found or 'none found'}", flush=True)
