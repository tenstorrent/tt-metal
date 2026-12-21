# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the time of a P prefill step goes, on the served path (lane pfint).

The vLLM adapter (``DeepseekV41ForCausalLM.initialize_vllm_model``: D + P + APC + the boot's P trace captures, as the server builds it) is
driven with the plugin's prefill protocol (``prefill_forward`` with start_pos / prefill_final / prefill_total / request_ids), without vLLM,
one request at a time, no decode in between. Scenarios (PF_SCEN, comma list):
  cold_lane : a cold 300-token prompt (the 1024 lane);
  cold_one  : a cold 2,900-token prompt (one 5120 final chunk at 0);
  f32k      : a cold 33,000-token prompt; its final piece is the one near 32k;
  hit_lane  : f32k's prompt + 300 tokens, resumed at its APC hit (a lane hit);
  hit_s     : f32k's prompt + 2,000 tokens at the hit (a 5120 final, suffix <= 2688);
  hit_m     : f32k's prompt + 3,000 tokens at the hit (one zone chunk, suffix in (2688, R + 511]);
  hit_l     : f32k's prompt + 4,200 tokens at the hit (suffix > 2688: the classes the boot does not capture);
  f128k     : a cold 131,000-token prompt; its final piece is the one near 128k;
  long      : a cold PF_LONG-token prompt (527,000); its non-final pieces at PF_LONG_AT (0, 30720, 128000, 522240) and its final piece.
  hit_s_eager : hit_s with its chunk forced eager (PF_FORCE_EAGER for this request only: the served eager hit final);
  img_s / img_l : a cold prompt of 50 text tokens + one image (560 x 420 / 1120 x 840 random pixels) + 150 text tokens (tower + image chunk).
PF_MOE_GRID=x,y: the MoE block's grid (set_max_grid) held at x by y while DS41_MAX_WORKER_CORES / DS41_NONMM_MAX_CORES cap every other P op
(core-count scaling of the non-MoE ops; the routed-expert plan needs >= 10 columns).
Every piece is timed: host time inside prefill_forward (call), the device drain after it (sync), the driver's step dict (enqueue / sync / waits).
``long`` also runs its pieces back to back without a sync (``pipe``: the served continuation) for the per-piece wall.

Profiler (TT_METAL_DEVICE_PROFILER=1): the OpRecorder (op_table_recorder, plus ttnn.bringup) runs from the start, so every P trace captured
at boot carries its ops' device-operation ids, callers and shapes; the marks name P's embed / layers / the wire's parts. A profiled piece is
bracketed by ReadDeviceProfiler calls (flush before, read after); its eager programs are the device-op ids [i0, i1) and its trace replays the
(trace id, replay ordinal) pairs logged by the execute_trace wrapper. tt-metal writes cpp_device_perf_report.csv at device close; the
post-processing (pfint/tools/pf_tables.py) cuts every piece out of it.

Outputs (PF_OUT): steps.json (every piece: timing, step dict, trace replays, op ids, profiled or not), oprows.json (recorder rows + marks),
replays.json (every execute_trace call: tid, ordinal, step tag), meta.json.
"""

import json
import os
import time
import types

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import op_table_recorder as ORM
from models.demos.blackhole.deepseek_v41_flash.tests import test_b16_server_like as SL
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

OUT = os.environ.get("PF_OUT", "/out")
B = int(os.environ.get("PF_B", "8"))
CTX = int(os.environ.get("PF_CTX", "1044480"))
SCEN = [
    s
    for s in os.environ.get("PF_SCEN", "cold_lane,cold_one,f32k,hit_lane,hit_s,hit_m,hit_l,f128k,long").split(",")
    if s
]
LONG = int(os.environ.get("PF_LONG", "527000"))
LONG_AT = [int(x) for x in os.environ.get("PF_LONG_AT", "0,30720,128000,522240").split(",") if x]
F128_AT = [
    int(x) for x in os.environ.get("PF_F128_AT", "").split(",") if x
]  # (f128k: more profiled piece starts than the final)
PROF = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"
REC = os.environ.get("PF_REC", "1" if PROF else "0") == "1"
PIPE = os.environ.get("PF_PIPE", "1") == "1"
CPROF = os.environ.get("PF_CPROF", "0") in (
    "1",
    "logits",
)  # ("logits": only the exactness runs of PF_AB, so the timed runs stay unperturbed)
CPROF_ONLY_LOGITS = (
    os.environ.get("PF_CPROF", "0") == "logits"
)  # (a cProfile of every piece's host call: OUT/cprof/<tag>.pstats)
# PF_AB=<env var>[,<env var>...] (live switches the model reads per call, flipped together): every request runs PF_AB_REPS times with the switch 0 then 1, each with device
# sampling (the served path: timing) and then with host logits (the first token's logits hashed: the exactness check)
AB = os.environ.get("PF_AB", "")
AB_REPS = int(os.environ.get("PF_AB_REPS", "2"))
LOGITS = [False]
# PF_REPS=n: the scenario list n times, each pass with its own prompts (seed offset; images too), so every pass meets the same APC state.
# PF_LOGITS_PASS=1: one more pass with host logits (argmax + sha1 of the first token's fp32 logits): two boots that run the same passes
# meet the same APC state there, so their logits compare request by request (a flag set at boot, traced classes included).
REPS = int(os.environ.get("PF_REPS", "1"))
LOGITS_PASS = os.environ.get("PF_LOGITS_PASS", "0") == "1"
SEED_OFF = [0]


def _params():
    p = {
        "l1_small_size": 24576,
        "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
        "trace_region_size": int(os.environ.get("DSV41_TRACE_REGION", "1200000000")),
        "num_command_queues": int(os.environ.get("TT_NUM_COMMAND_QUEUES", "2")),
    }
    rc = PD.fabric_capability().get("fabric_config", {}).get("router_config")
    if rc is not None:
        p["fabric_router_config"] = rc
    if os.environ.get("DSV41_HARNESS_WL1"):
        p["worker_l1_size"] = int(os.environ["DSV41_HARNESS_WL1"])
    return p


def _log(m):
    print(m, flush=True)


class Book:
    """execute_trace calls (tid, per-tid ordinal, step tag) and the recorder's marks of P's parts"""

    def __init__(self):
        self.tag = "boot"
        self.replays = []
        self.count = {}
        self.rec = None
        self.depth = 0
        self.keys = []  # (step tag, P chunk trace key or None, captured)
        self.xt = []  # (perf_counter of every execute_trace call: a piece's host timeline relative to its call start)
        self.keylog = []  # (PF_KEYLOG) every key decision / tap arm / carry-ids refusal

    def install(self):
        if REC:
            # P's fork ops live in ttnn.bringup and its submodules
            extra = [("ttnn.bringup", lambda: ttnn.bringup)]
            for n in dir(ttnn.bringup):
                v = getattr(ttnn.bringup, n, None)
                if isinstance(v, types.ModuleType) or type(v).__name__ == "module":
                    extra.append((f"ttnn.bringup.{n}", lambda v=v: v))
            ORM.NAMESPACES.extend(extra)
            self.rec = ORM.OpRecorder()
            self.rec.install()
        orig = ttnn.execute_trace
        book = self

        def xt(md, tid, *a, **k):
            t = int(tid)
            book.count[t] = book.count.get(t, 0) + 1
            book.replays.append((book.tag, t, book.count[t], ORM.dev_id()))
            book.xt.append(time.perf_counter())
            return orig(md, tid, *a, **k)

        ttnn.execute_trace = xt
        self._marks()

    def mark(self, name):
        if self.rec is not None:
            self.rec.mark(name)

    def _marks(self):
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW
        from models.demos.deepseek_v41_flash_d_p.tt import model as PM

        book = self

        def wrap(cls, attr, name_of):
            f = getattr(cls, attr, None)
            if f is None:
                return

            def w(*a, **k):
                # (the recorder runs only inside P's calls: D's boot would add millions of rows)
                book.mark(name_of(a, k))
                book.depth += 1
                if book.rec is not None:
                    book.rec.enabled = True
                try:
                    return f(*a, **k)
                finally:
                    book.depth -= 1
                    if book.rec is not None:
                        book.rec.enabled = book.depth > 0
                    book.mark(f"/{name_of(a, k)}")

            setattr(cls, attr, w)

        wrap(PM.TtDS41Model, "embed", lambda a, k: "P.embed")
        wrap(PM.TtDS41Model, "layer", lambda a, k: f"P.L{int(a[1])}")
        wrap(PM.TtDS41Model, "end_chunk", lambda a, k: "P.end_chunk")
        for nm in ("chunk", "carries", "_final", "_tail_finish", "_bind_store", "_engram", "_input"):
            wrap(PW.PoneBackend, nm, lambda a, k, nm=nm: f"W.{nm}")
        wrap(PT.PTail, "finish", lambda a, k: "T.finish")
        try:
            from models.demos.blackhole.deepseek_v41_flash.tt import p_vision as PVM

            wrap(PVM, "prepare_step", lambda a, k: "V.prepare")
        except Exception:  # noqa: BLE001 - no vision module: text scenarios only
            pass
        from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as RA

        f_key = RA.DS41PrefillRuntime._ptrace_key

        def key_w(rt, *a, **k):
            w0 = dict(getattr(rt, "ptrace_why", {}) or {})
            key = f_key(rt, *a, **k)
            if key is not None and book.tag != "boot" and os.environ.get("PF_FORCE_EAGER", "0") == "1":
                # (the A/B's eager arm: the same chunk without its trace)
                rt.ptrace_why["pf forced eager"] = rt.ptrace_why.get("pf forced eager", 0) + 1
                key = None
            ts = getattr(rt, "ptraces", None)
            book.keys.append((book.tag, str(key), bool(key is not None and ts is not None and key in ts.traces)))
            if os.environ.get("PF_KEYLOG", "0") == "1":  # (every chunk's key at boot and after: start, end, key, why)
                w1 = dict(getattr(rt, "ptrace_why", {}) or {})
                why = [x for x in w1 if w1[x] != w0.get(x, 0)]
                book.keylog.append((book.tag, int(a[1]), int(a[2]), str(a[3]), str(key), why))
            return key

        RA.DS41PrefillRuntime._ptrace_key = key_w
        f_arm = PW.PoneBackend.tap_arm

        def arm_w(be, user, at):
            ok = f_arm(be, user, at)
            book.keylog.append((book.tag, "tap_arm", int(user), int(at), bool(ok)))
            return ok

        PW.PoneBackend.tap_arm = arm_w
        f_pre = RA._prewrite_carry_ids

        def pre_w(st, start, reads):
            why = f_pre(st, start, reads)
            if why is not None:
                book.keylog.append((book.tag, "prewrite_refused", int(start), str(why)))
            return why

        RA._prewrite_carry_ids = pre_w


BOOK = Book()


def _first_of(out):
    """the first token (device sampling) or (argmax, sha1 of the fp32 logits' bytes) (host logits)"""
    import hashlib

    if out is None:
        return None
    t = torch.as_tensor(out)
    if t.numel() == 0:
        return None
    if t.dim() >= 2 and t.shape[-1] > 1:
        v = t.reshape(-1).float().contiguous()
        return [int(v.argmax()), hashlib.sha1(v.numpy().tobytes()).hexdigest()]
    return int(t.reshape(-1)[0])


def _ids(n, seed):
    g = torch.Generator().manual_seed(seed + SEED_OFF[0])
    return torch.randint(100, 120000, (n,), generator=g, dtype=torch.int64).tolist()


class Driver:
    def __init__(self, md, m):
        self.md, self.m = md, m
        self.steps = []
        self.prof_at = set()
        self.rid = 0

    def _why(self):
        """P runtime's eager-chunk reasons (cumulative counts)"""
        try:
            from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

            return dict(getattr(PW.inner_of(self.m.pp.backend).p.runtime, "ptrace_why", {}) or {})
        except Exception:  # noqa: BLE001 - reporting only
            return {}

    def _sync(self):
        ttnn.synchronize_device(self.md)

    def piece(self, tag, slot, ids, rid, lo, hi, total, prof=False, sync=True, mm=None):
        md, m = self.md, self.m
        toks = torch.tensor(ids, dtype=torch.int32).reshape(
            1, -1
        )  # (the plugin passes the whole prompt; prompt_lens = the piece end)
        if sync:
            self._sync()
        if prof:
            ttnn.ReadDeviceProfiler(md)  # flush: the programs before this piece
        why0 = self._why()
        BOOK.tag = tag
        i0 = ORM.dev_id()
        nrep0, nkey0, nxt0 = len(BOOK.replays), len(BOOK.keys), len(BOOK.xt)
        cp = None
        if CPROF and (LOGITS[0] or not CPROF_ONLY_LOGITS):
            import cProfile

            cp = cProfile.Profile()
            cp.enable()
        t0 = time.perf_counter()
        first = m.prefill_forward(
            toks,
            prompt_lens=[hi],
            empty_slots=[slot],
            enable_trace=True,
            sampling_params=None if LOGITS[0] else SL.Sim.sp(1),
            start_pos=torch.tensor([lo], dtype=torch.int64),
            prefill_final=[hi >= total],
            prefill_total=[total],
            request_ids=[rid],
            **(mm or {}),
        )
        t1 = time.perf_counter()
        if cp is not None:
            cp.disable()
            os.makedirs(os.path.join(OUT, "cprof"), exist_ok=True)
            cp.dump_stats(os.path.join(OUT, "cprof", f"{tag.replace('@', '_')}.pstats"))
        if sync:
            self._sync()
        t2 = time.perf_counter()
        i1 = ORM.dev_id()
        if prof:
            ttnn.ReadDeviceProfiler(md)
        BOOK.tag = "idle"
        pp = getattr(m, "pp", None)
        s = dict(
            tag=tag,
            rid=rid,
            lo=lo,
            hi=hi,
            total=total,
            final=hi >= total,
            call_ms=round(1e3 * (t1 - t0), 2),
            drain_ms=round(1e3 * (t2 - t1), 2) if sync else None,
            step=dict(getattr(pp, "last", {}) or {}),
            first=_first_of(first),
            ab={**{x: os.environ.get(x, "") for x in AB.split(",") if x}, "logits": LOGITS[0]} if AB else None,
            i0=i0,
            i1=i1,
            replays=[(t, o) for _tag, t, o, _ in BOOK.replays[nrep0:]],
            xt_ms=[round(1e3 * (x - t0), 1) for x in BOOK.xt[nxt0:]],
            keys=[(k_, c_) for _t, k_, c_ in BOOK.keys[nkey0:]],
            eager_why={k: v - why0.get(k, 0) for k, v in self._why().items() if v != why0.get(k, 0)},
            prof=prof,
        )
        self.steps.append(s)
        _log(
            f"PF_STEP {tag} [{lo},{hi}) of {total} final {s['final']} call {s['call_ms']} drain {s['drain_ms']} "
            f"ops {i1 - i0} replays {len(s['replays'])} eager_why {json.dumps(s['eager_why'])} step {json.dumps(s['step'])}"
        )
        return s

    def request(self, name, slot, ids, start=0, prof=None, pipe=False):
        if not AB:
            return self._request(name, slot, ids, start, prof, pipe)
        out = None
        names = [x for x in AB.split(",") if x]  # (several switches flip together)

        def arm(v, lg):
            for x in names:
                os.environ[x] = v
            LOGITS[0] = lg

        out = None
        # timing: every run gets new tokens after ``start`` (the same tokens again find the host's Engram table rows in the CPU caches)
        for rep in range(AB_REPS):
            for v in ("0", "1") if rep % 2 == 0 else ("1", "0"):
                arm(v, False)
                fresh = list(ids[:start]) + _ids(len(ids) - start, 7919 * (rep + 1) + 104729 * int(v) + len(ids))
                out = self._request(f"{name}[ab={v}]#{rep}", slot, fresh, start, prof, pipe)
        # exactness: the same tokens with the switch off and on, host logits
        for v in ("0", "1"):
            arm(v, True)
            self._request(f"{name}[ab={v},logits]", slot, ids, start, prof, pipe)
        arm("0", False)
        return out

    def _request(self, name, slot, ids, start=0, prof=None, pipe=False, mm=None):
        """every piece of [start, len(ids)) as the plugin cuts them (pone_wire.piece_ends); ``prof``: the piece starts to profile ('final' =
        the final piece); ``pipe``: no sync between non-final pieces (a second, unprofiled pass)"""
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
        from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

        total = len(ids)
        ends = PW.piece_ends(total, PT.zone_rows(), start=start)
        self.rid += 1
        rid = f"pfint-{name}-{self.rid}"
        lo = start
        prof = set(prof or ()) if SEED_OFF[0] == 0 and not LOGITS[0] else set()
        out = []
        tw = time.perf_counter()
        for hi in ends:
            p = PROF and ((hi >= total and "final" in prof) or lo in prof)
            out.append(
                self.piece(f"{name}@{lo}", slot, ids, rid, lo, hi, total, prof=p, sync=(not pipe) or hi >= total, mm=mm)
            )
            lo = hi
        wall = round(1e3 * (time.perf_counter() - tw), 1)
        self.m.release_request(slot)
        _log(f"PF_REQ {name} {rid} start {start} total {total} pieces {len(ends)} wall {wall} ms pipe {pipe}")
        return out, wall


def _image_prompt(m, sc):
    """(token ids, start 0, mm kwargs) of 50 text tokens + one image + 150 text tokens, as the plugin passes them (test_vision_server_like's image)"""
    import numpy as np
    from PIL import Image

    from models.demos.blackhole.deepseek_v41_flash.tt import vision_prompt as VP

    va = m.vision.a
    wh = (560, 420) if sc == "img_s" else (1120, 840)
    rng = np.random.RandomState((1 if sc == "img_s" else 2) + SEED_OFF[0])
    im = Image.fromarray(rng.randint(0, 255, (wh[1], wh[0], 3)).astype(np.uint8))
    patches, n_h, n_w, h, w = VP.patchify_pil(im, va)
    span = h * (w + 1) + 2
    text = _ids(200, 77 if sc == "img_s" else 78)
    ids = text[:50] + [int(va.image_token_id)] * span + text[50:]
    mm = dict(
        pixel_values=[[patches.reshape(n_h * n_w, -1)]],
        image_grid_thw=[[torch.tensor([1, n_h, n_w])]],
        mm_placeholder_offsets=[[50]],
        mm_placeholder_lengths=[[span]],
        mm_identifiers=[[f"pfimg-{sc}-{SEED_OFF[0]}"]],
    )
    _log(f"PF_IMAGE {sc} {wh[0]}x{wh[1]} vit {n_h}x{n_w} llm {h}x{w} span {span} tokens {len(ids)}")
    return ids, mm


def _moe_grid():
    """PF_MOE_GRID=x,y: the MoE block adapters' max_grid held at x by y (the other P ops follow DS41_MAX_WORKER_CORES)"""
    g = os.environ.get("PF_MOE_GRID", "")
    if not g:
        return
    x, y = (int(v) for v in g.split(","))
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_main_adapter as MA
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MV

    for mod in (MA, MV):
        mod.max_grid = lambda dev=None, x=x, y=y: ttnn.CoreCoord(x, y)
    _log(f"PF_MOE_GRID {x}x{y}")


def _mb_a2a(md):
    """microbench (scenario mb_a2a): the attention SP->TP reshard's all_to_all at the P step's shapes, num_links 1..4; the outputs must be equal"""
    import statistics

    from models.demos.deepseek_v41_flash_d_p.tt.common import DRAM

    cases = [
        ("q [1,8,1280,512] bf16 in1 out2", (1, 8, 1280, 512), ttnn.bfloat16, 1, 2),
        ("o [1,8,160,4096] bfp8 in2 out1", (1, 8, 160, 4096), ttnn.bfloat8_b, 2, 1),
    ]
    for name, shp, dt, idim, odim in cases:
        x = ttnn.from_torch(
            torch.randn(*shp).bfloat16(),
            device=md,
            layout=ttnn.TILE_LAYOUT,
            dtype=dt,
            memory_config=DRAM,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        ref = None
        for nl in (1, 2, 3, 4):
            try:
                ts = []
                for i in range(12):
                    ttnn.synchronize_device(md)
                    t = time.perf_counter()
                    y = ttnn.experimental.all_to_all_async_generic(
                        x, in_dim=idim, out_dim=odim, num_links=nl, memory_config=DRAM, cluster_axis=1
                    )
                    ttnn.synchronize_device(md)
                    ts.append(1e3 * (time.perf_counter() - t))
                    if i < 11:
                        ttnn.deallocate(y)
                h = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))
                same = ref is None or bool(torch.equal(h, ref))
                ref = h if ref is None else ref
                _log(
                    f"PF_MB_A2A {name} num_links {nl}: median {statistics.median(ts[2:]):.3f} ms min {min(ts[2:]):.3f} equal_to_first {same}"
                )
                ttnn.deallocate(y)
            except Exception as e:  # noqa: BLE001
                _log(f"PF_MB_A2A {name} num_links {nl}: {type(e).__name__}: {str(e)[:200]}")
        ttnn.deallocate(x)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(_params(), id="served")], indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_pf_step_prof(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm import DeepseekV41ForCausalLM

    os.makedirs(OUT, exist_ok=True)
    md = mesh_device
    SL._stub_plugin()
    _moe_grid()
    BOOK.install()
    T0 = time.time()
    m = DeepseekV41ForCausalLM.initialize_vllm_model(SL._hf_config(), md, B, CTX)
    boot_s = round(time.time() - T0, 1)
    _log(f"PF_READY boot {boot_s} s")
    BOOK.tag = "idle"
    d = Driver(md, m)
    reqs = {}
    passes = [(r, False) for r in range(REPS)] + ([(REPS, True)] if LOGITS_PASS else [])
    try:
        for p_i, p_logits in passes:
            SEED_OFF[0] = 1000003 * p_i
            LOGITS[0] = p_logits
            _log(f"PF_PASS {p_i} logits {p_logits}")
            s32 = _ids(33000, 32)
            s128 = _ids(131000, 128)
            _scen_pass(
                d, md, m, reqs, s32, s128, sfx="" if p_i == 0 and not p_logits else ("#L" if p_logits else f"#{p_i}")
            )
        LOGITS[0] = False
    finally:
        _finish(d, reqs, boot_s)


def _scen_pass(d, md, m, reqs, s32, s128, sfx):
    if True:
        for sc0 in SCEN:
            sc = sc0
            t = time.time()
            nm = sc0 + sfx
            try:
                if sc == "cold_lane":
                    reqs[nm] = d.request(nm, 0, _ids(300, 3), prof={0})
                elif sc == "cold_one":
                    reqs[nm] = d.request(nm, 0, _ids(2900, 29), prof={0})
                elif sc == "f32k":
                    reqs[nm] = d.request(nm, 0, s32, prof={"final"})
                elif sc in ("hit_lane", "hit_s", "hit_m", "hit_l"):
                    extra = {"hit_lane": 300, "hit_s": 2000, "hit_m": 3000, "hit_l": 4200}[sc]
                    ids = s32 + _ids(extra, 40 + extra)
                    reqs[nm] = d.request(nm, 0, ids, start=32768, prof={32768, "final"})
                elif sc == "hit_s_eager":
                    ids = s32 + _ids(2000, 2040)
                    os.environ["PF_FORCE_EAGER"] = "1"
                    try:
                        reqs[nm] = d._request(nm, 0, ids, start=32768, prof={32768, "final"})
                    finally:
                        os.environ["PF_FORCE_EAGER"] = "0"
                elif sc in ("img_s", "img_l"):
                    ids, mm = _image_prompt(m, sc)
                    reqs[nm] = d._request(nm, 0, ids, start=0, prof={0, "final"}, mm=mm)
                elif sc == "f128k":
                    reqs[nm] = d.request(nm, 0, s128, prof={"final"} | set(F128_AT))
                elif sc in (
                    "cold_s",
                    "hit_lane_s",
                    "hit_main_s",
                ):  # (short-context hits: the prompt 2,000 tokens, its APC tip at 1,536)
                    s2 = _ids(2000, 22)
                    if sc == "cold_s":
                        reqs[nm] = d.request(nm, 0, s2, prof={"final"})
                    else:
                        extra = 500 if sc == "hit_lane_s" else 2000
                        reqs[nm] = d.request(nm, 0, s2 + _ids(extra, 60 + extra), start=1536, prof={1536, "final"})
                elif sc == "mb_a2a":
                    _mb_a2a(md)
                elif sc == "hit128":
                    reqs[nm] = d.request(nm, 0, s128 + _ids(2000, 2128), start=130560, prof={130560, "final"})
                elif sc == "long":
                    ids = _ids(LONG, 527)
                    reqs[nm] = d.request(nm, 0, ids, prof=set(LONG_AT) | {"final"})
                    if PIPE:
                        reqs[nm + "_pipe"] = d.request(nm + "_pipe", 0, ids, pipe=True)
                else:
                    _log(f"PF unknown scenario {sc}")
                    continue
            except Exception as e:  # noqa: BLE001 - a failing scenario is a finding; the next one still runs
                import traceback

                _log(f"PF_SCEN_ERROR {nm}: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
                try:
                    m.release_request(0)
                except Exception:  # noqa: BLE001
                    pass
            _log(f"PF_SCEN_DONE {nm} {round(time.time() - t, 1)} s")


def _finish(d, reqs, boot_s):
    if True:
        json.dump(d.steps, open(os.path.join(OUT, "steps.json"), "w"), indent=0)
        json.dump(BOOK.replays, open(os.path.join(OUT, "replays.json"), "w"))
        json.dump(
            dict(
                boot_s=boot_s,
                B=B,
                ctx=CTX,
                scen=SCEN,
                prof=PROF,
                rec=REC,
                req_walls={k: v[1] for k, v in reqs.items()},
                boot_keys=sorted({k_ for t_, k_, c_ in BOOK.keys if t_ == "boot"}),
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k.startswith(
                        ("DSV41_", "DS41_", "PONE_", "P7_", "TT_METAL_PROFILER", "TT_METAL_DEVICE_PROFILER", "PF_")
                    )
                },
            ),
            open(os.path.join(OUT, "meta.json"), "w"),
            indent=1,
        )
        if BOOK.keylog:
            json.dump(BOOK.keylog, open(os.path.join(OUT, "keylog.json"), "w"))
        if BOOK.rec is not None:
            json.dump(dict(rows=BOOK.rec.rows, marks=BOOK.rec.marks), open(os.path.join(OUT, "oprows.json"), "w"))
        _log(f"PF_DONE steps {len(d.steps)} replays {len(BOOK.replays)} rows {len(BOOK.rec.rows) if BOOK.rec else 0}")
