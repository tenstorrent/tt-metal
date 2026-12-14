"""t1897 host dry run of fix1897.py: no device is opened or probed. A rig file, not part of the branch.

data   the driver's host side on task 1890's saved arrays: file sha256 against meta.json, the host constants against
       the saved device constants of both arms, the saved masks against each other and against the no-hit masks.
mock   the driver's test body on stand-in tensors: the branch's own SolRouteConstants.set, SolPrepass.prepare and
       forward run on host arrays (the uploads, the two composing ops, the pool, the gather, the route program and
       the tracer are replaced); the route stand-in is (v6s's saved mask | no-hit mask) * valid_blocks.
bad    the mock with a constants set that ignores a new sink and another that reallocates: rows must fail.

Run from the branch tree with the host build on PYTHONPATH (see the task's dry-run command).
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/home/smarton/fasth3/data/t1890"
os.environ["T1897_V6"] = f"{DATA}/v6"
os.environ["T1897_V6S"] = f"{DATA}/v6s"
os.environ["T1897_SINK"] = f"{DATA}/in/sink-text_audio-v6.npy"
os.environ["T1897_OUT"] = f"{HERE}/dry-fix.json"
os.environ["T1897_TRACE"] = "1"
os.environ.pop("T1897_DEADLINE", None)

import numpy as np
import torch

torch.set_num_threads(4)
import ttnn as real_ttnn

spec = importlib.util.spec_from_file_location("fix1897", f"{HERE}/fix1897.py")
fix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fix)
spm = fix.spm
REAL = {"consts": spm.SolRouteConstants, "prepass": spm.SolPrepass}
S, ROWS_MESH, H, HD = fix.SHARDS, 4, fix.HEADS, fix.HEADS_DEV
RESULT = {}


def say(name, ok, **kw):
    RESULT[name] = bool(ok)
    print(("ok   " if ok else "FAIL ") + name + " " + json.dumps(kw, default=str), flush=True)


# ----------------------------------------------------------------------------- data


def data():
    fx = fix.Fixture()
    d = fx.details()
    say("fixture files and sets", d["ok"], **{k: v for k, v in d.items() if k != "ok"})
    exp = {"prefix": fx.expect(None), "S": fx.expect(fx.S), "T": fx.expect(fx.T)}
    say("the unsorted set with duplicates is S", fx.expect(fx.S_messy) is exp["S"], ids=len(fx.S_messy))
    for arm, own, other in (("v6", "prefix", "S"), ("v6s", "S", "prefix")):
        saved = fx.saved_constants(arm)
        # the saved device constants stand in for a device read; geo was saved as float32, so its stand-in is the host's
        dev = {k: v.astype(np.float32) for k, v in saved.items()}
        dev["geo"] = np.broadcast_to(exp[own]["geo"], saved["geo"].shape).copy()
        cmp = fix.compare_constants(dev, exp[own], saved)
        say(f"1890 device constants of {arm} against the host's {own}", fix.clean(cmp), host=fix.nonzero(cmp["host"]),
            saved=fix.nonzero(cmp["saved"]), cells=int(sum(v.size for v in dev.values())))
        geo_f32 = fix.diff_count(saved["geo"], exp[own]["geo"].astype(np.float32))
        say(f"1890 geo page of {arm} (float32) against the host words", geo_f32 == 0, differ=geo_f32,
            words=[int(x) for x in exp[own]["geo"][0, 0, 0, :2]])
        wrong = fix.compare_constants(dev, exp[other])
        say(f"{arm} against the host's {other} is caught", not fix.clean(wrong), host=fix.nonzero(wrong["host"]))
    wrong_t = fix.compare_constants({k: exp["S"][k] for k in fix.CONST_KEYS}, exp["T"])
    say("S against the host's T is caught", any(wrong_t["host"].values()), host=fix.nonzero(wrong_t["host"]))

    masks = {arm: fx.load(arm, "mask.bits.npy") for arm in ("v6", "v6s")}
    delta = fix.bits_differ(masks["v6"], masks["v6s"])
    say("saved masks differ in 3,303,411 words", delta == fix.DELTA_1890, differ=delta,
        slow_count=int(np.unpackbits(masks["v6"] ^ masks["v6s"]).sum()))
    nohit = {"v6": fx.no_hit_bits(None), "v6s": fx.no_hit_bits(fx.S)}
    for arm in masks:
        ones = int(np.unpackbits(masks[arm]).sum())
        outside = fix.bits_differ(nohit[arm] & ~masks[arm], np.zeros_like(nohit[arm]))
        say(f"saved mask of {arm}: ones as meta, holds its no-hit mask", ones == fx.route[arm]["mask"]["ones"] and outside == 0,
            ones=ones, meta=fx.route[arm]["mask"]["ones"], no_hit_words_not_kept=outside,
            no_hit_ones=int(np.unpackbits(nohit[arm]).sum()))
    # the stand-in route of the mock: hits read from the v6s mask reproduce the v6 mask under the prefix constants
    valid = np.packbits(np.broadcast_to(exp["prefix"]["valid_blocks"] != 0, (S, H) + exp["prefix"]["valid_blocks"].shape[2:]), axis=-1)
    rebuilt = (masks["v6s"] | nohit["v6"]) & valid
    say("v6 mask == (v6s mask | prefix no-hit mask) * valid_blocks", fix.bits_differ(rebuilt, masks["v6"]) == 0,
        differ=fix.bits_differ(rebuilt, masks["v6"]), host_no_hit_masks_differ=fix.bits_differ(nohit["v6"], nohit["v6s"]))

    # the means: bit patterns -> float32 -> bit patterns. No ttnn tensor is made here: a host ttnn.from_torch in tile
    # layout makes this build look for chips (tt_cluster.cpp), which a dry run must not do.
    for name in ("qbar.u16.npy", "kc.u16.npy"):
        bits = fx.load("v6", name)
        f = fix.bf16_floats(bits)
        back, exact = fix.bf16_bits(f)
        say(f"{name}: the float32 round trip keeps the bits", exact and bool((back == bits).all()), shape=list(bits.shape),
            not_finite=int((~np.isfinite(f)).sum()))
    return fx


# ----------------------------------------------------------------------------- mock


class FakeT:
    """A stand-in mesh tensor: `full` is every device's copy, [shards, mesh rows (x heads), ...], or a callable."""

    count = 0

    def __init__(self, full, per_device, dtype, layout):
        FakeT.count += 1
        self.full, self.shape, self.dtype, self.layout = full, list(per_device), dtype, layout
        self.address, self.live = 0x10000 * FakeT.count, True

    def buffer_address(self):
        return self.address

    def is_allocated(self):
        return self.live

    def host(self):
        return self.full() if callable(self.full) else self.full


class Shim:
    """ttnn for the driver and for sol_prepass.py: the device ops they call, on FakeT. Of the real module only
    these constants pass through, so no real ttnn function can run in the mock."""

    CONSTANTS = ("bfloat16", "uint32", "TILE_LAYOUT", "ROW_MAJOR_LAYOUT", "Topology")

    def __getattr__(self, name):
        if name not in self.CONSTANTS:
            raise AttributeError(f"the mock has no ttnn.{name}")
        return getattr(real_ttnn, name)

    @staticmethod
    def add(a, b, output_tensor):
        output_tensor.full = a.full + b.full

    @staticmethod
    def multiply(a, b, output_tensor):
        output_tensor.full = a.full * b.full

    @staticmethod
    def deallocate(t):
        t.live = False

    @staticmethod
    def synchronize_device(mesh):
        pass

    @staticmethod
    def ConcatMesh2dToTensor(mesh, dims, mesh_shape):
        assert dims == [1, 0] and mesh_shape == (4, 8), (dims, mesh_shape)
        return "composer"

    @staticmethod
    def to_torch(t, mesh_composer=None):
        assert mesh_composer == "composer" and t.live
        return t.host()


class FakeConstants(REAL["consts"]):
    """The branch's set() with the upload replaced: a host array per name, rewritten in place."""

    stale = False  # bad: ignore every rewrite of the three vectors
    realloc = False  # bad: a rewrite allocates another tensor

    def _upload(self, name, t, *, shard, dtype=real_ttnn.bfloat16, layout=real_ttnn.TILE_LAYOUT):
        assert t.shape[0] == (S if shard else 1) and t.shape[1] == 1, (name, t.shape)
        full = t.expand(S, ROWS_MESH, *t.shape[2:]).clone()
        full = full.float() if dtype == real_ttnn.bfloat16 else torch.from_numpy(full.numpy().astype(np.uint32))
        if name in self.tensors and not self.realloc:
            if not (self.stale and name in ("full_cols", "sink_cols", "prefix_rows")):
                self.tensors[name].full = full
        else:
            self.tensors[name] = FakeT(full, [1, 1, *t.shape[2:]], dtype, layout)


class FakePrepass(REAL["prepass"]):
    """The branch's prepare() and forward() with the pool, the gather and the route program replaced."""

    def _run_pool(self, q, k, v, persistent=True):
        st = self._state
        assert list(q.shape) == [1, HD, self.geo.rows, fix.DIM], q.shape
        if st["pool_outs"] is None:
            st["pool_outs"] = [FakeT(None, [1, HD, self.geo.nb_pad, fix.DIM], real_ttnn.bfloat16, real_ttnn.TILE_LAYOUT) for _ in range(3)]
        return st["pool_outs"]

    def _gather(self, t, *, barrier=False):
        return FakeT(None, [1, HD, self.geo.n_blocks_pad, fix.DIM], real_ttnn.bfloat16, real_ttnn.TILE_LAYOUT)

    def _run_route(self, q_bar, kc):
        st, geo = self._state, self.geo
        if st["route_prog"] is None:
            st["route_prog"] = object()
            self.route_units = (HD * S, S)
        c, v = st["const_or"].full, st["valid_blocks"].full  # [S, 4, nbp, nbg]
        heads = (S, ROWS_MESH, HD, geo.nb_pad, geo.n_blocks_pad)
        pack = lambda x: np.packbits(np.broadcast_to(x.numpy()[:, :, None], heads).reshape(S, H, *heads[3:]), axis=-1)
        bits = pack((c > 0.5) & (v != 0))
        hits = getattr(q_bar, "hits", None)  # the means of zeros hit nothing
        if hits is not None:
            bits = bits | (hits & pack(v != 0))
        full = lambda: torch.from_numpy(np.unpackbits(bits, axis=-1).astype(np.uint32))
        return FakeT(full, [1, HD, geo.nb_pad, geo.n_blocks_pad], real_ttnn.uint32, real_ttnn.ROW_MAJOR_LAYOUT)


class FakeTracer:
    live: list = []

    def __init__(self, function, device=None):
        self.function, self.out, self.trace_captured, self.replay_count = function, None, False, 0
        self.capture_count = 0
        FakeTracer.live.append(self)

    def __call__(self, *args):
        new = self.function(*args)
        if self.trace_captured:
            self.out.full = new.full
            self.replay_count += 1
        else:
            self.out, self.trace_captured, self.capture_count = new, True, 1
        return self.out

    def release_trace(self):
        self.trace_captured = False
        FakeTracer.live.remove(self)


class Mesh:
    shape = (4, 8)


def mock(fx, label, consts_cls=FakeConstants, prepass_cls=FakePrepass, deadline=0.0):
    hits = fx.load("v6s", "mask.bits.npy")

    def from_torch(x, *, device, dtype, layout, mesh_axes):
        per = [n // device.shape[a] if a is not None else n for n, a in zip(x.shape, mesh_axes)]
        t = FakeT(None, per, dtype, layout)
        if mesh_axes[1] is not None:  # the saved means: [shards or 1, 56 heads, ...]
            t.full = x.expand(S, *x.shape[1:])
            t.hits = hits
        return t

    shim = Shim()
    fix.ttnn = spm.ttnn = shim
    fix.from_torch, fix.Tracer, fix.CCLManager = from_torch, FakeTracer, (lambda **kw: object())
    fix.live_tracers = spm.live_tracers = lambda: list(FakeTracer.live)
    spm.SolRouteConstants, spm.SolPrepass = consts_cls, prepass_cls
    fix.ROWS.clear()
    fix.STOP["signal"] = False
    fix.DEADLINE = deadline
    print(f"--- mock {label}", flush=True)
    fix.test_t1897(Mesh(), 1, 0, 2, real_ttnn.Topology.Ring, False)
    rows = json.load(open(fix.OUT))
    os.remove(fix.OUT)
    assert rows == json.loads(json.dumps(fix.ROWS, default=fix._plain)), "the JSON is not the rows"
    return {r["cell"]: r for r in rows}


def main():
    fx = data()
    rows = mock(fx, "as the branch")
    bad = sorted(c for c, r in rows.items() if not r["ok"])
    say("mock: every row ok", not bad and rows["end"]["ok"], rows=len(rows), not_ok=bad)
    counts = [len(rows[c]["uploads"]) for c in rows if c.startswith("A.") and c[2:].split()[0].isdigit()]
    say("mock: uploads per step are 10, 4, 0, 0, 4, 4, 4, 4, 4, 1, 4, 4, 4",
        counts == [10, 4, 0, 0, 4, 4, 4, 4, 4, 1, 4, 4, 4], counts=counts)
    say("mock: S mask differs from the prefix mask in 3,303,411 words",
        rows["B.S"]["words_differ_from_the_prefix_mask"] == fix.DELTA_1890, differ=rows["B.S"].get("words_differ_from_the_prefix_mask"))

    class Stale(FakeConstants):
        stale = True

    class Realloc(FakeConstants):
        realloc = True

    r = mock(fx, "bad: the vectors are never rewritten", Stale)
    bad = sorted(c for c, x in r.items() if not x["ok"])
    say("bad (stale vectors): the S steps and the S masks fail", {"A.1 S", "A.5 S after T", "A.4 T", "B.S", "C.masks", "D.replay after set(S)", "end"} <= set(bad)
        and r["A.0 prefix"]["ok"] and r["B.prefix"]["ok"], not_ok=bad)
    r = mock(fx, "bad: a rewrite allocates", Realloc)
    bad = sorted(c for c, x in r.items() if not x["ok"])
    say("bad (reallocation): the address rows fail", {"A.1 S", "A.addresses", "end"} <= set(bad) and r["A.0 prefix"]["ok"], not_ok=bad)

    class Boom(FakePrepass):
        def _run_route(self, q_bar, kc):
            raise RuntimeError("boom")

    r = mock(fx, "bad: the route program raises", prepass_cls=Boom)
    bad = sorted(c for c, x in r.items() if not x["ok"])
    say("bad (an exception): error rows, part A intact, the later parts still run and the end row is written",
        {"B.prefix", "B.S", "B.prefix again", "C", "D", "end"} <= set(bad) and r["A.12 prefix again"]["ok"]
        and "boom" in r["B.S"]["error"] and "E.libs after the parts" not in bad, not_ok=bad, error=r["B.S"]["error"][:200])
    r = mock(fx, "stop: past the deadline", deadline=1.0)
    say("stop: every part is a skipped row", all("skipped" in x for c, x in r.items() if c not in ("start", "end"))
        and r["end"]["stopped"] == "past T1897_DEADLINE", cells=list(r))

    failed = sorted(k for k, ok in RESULT.items() if not ok)
    print(f"DRY {len(RESULT) - len(failed)} of {len(RESULT)} checks ok" + (f"; failed: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
