# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-RINGLITE S2 / S3: the slice model on a REAL multi-device mesh (device d = converter slice ``--chips[d]``) with real CCL, against the
K-slice lockstep harness (K slice models on ONE chip, host-summed partials) with the same slices and inputs.

  mesh       1x2 mesh (FABRIC_1D, Topology.Linear): ``mesh_slices`` per-device weights, ``RingHooks`` (ttnn.all_reduce / all_gather inside the traces),
             ``--traced`` runs the model with trace (eager first call of every variant, then capture / replay) after the eager pass in a fresh model.
  lockstep   ``lockstep_step`` of K slice models on a 1x1 mesh (one chip of the claimed set), host sum in fp32 -> bf16, host concat of candidates.
  compare    CPU only: PCC / token agreement of two dumps.

  chips.sh run b5-ringlite -- timeout -s TERM 900 python run_ringlite.py mesh --layer-ids 0,3 --steps 8 --label s2_mesh
  chips.sh run b5-ringlite -- timeout -s TERM 900 python run_ringlite.py lockstep --layer-ids 0,3 --steps 8 --label s2_lock
  python run_ringlite.py compare --a s2_mesh_eager --b s2_lock          (no device)

S4 (1x4 ring, 40 layers, GDN aux in L1, 16.2 ms replay-only; the final-hidden tap buffer must NOT be a lazily allocated L1 tensor, `--tap-mc dram`):
  chips.sh run b5-ringlite -- python run_ringlite.py mesh --chips 0,1,2,3 --layer-ids all --fabric ring --steps 24 --traced --label s4_v1
  chips.sh run b5-ringlite -- env TT_VISIBLE_DEVICES=0 TT_MESH_GRAPH_DESC_PATH=<p150 descriptor> python run_ringlite.py mesh --chips 0 --layer-ids all \
      --hooks identity --ring-devices 4 --steps 24 --traced --no-eager --label s4_ctl        (1x1 identity-hooks control, same build)
"""

import argparse
import gc
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-ringlite/logs")
os.environ.pop("QWEN4_LAYER_IMPL", None)  # ttnn/layer.py of THIS tree (it is in the base now)

signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def dev0(t):
    """First device's copy of a mesh tensor as torch (to_torch has no composer-less path on a mesh)."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def all_devs(t):
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]


class Taps:
    """Final hidden (input of the LM head) of every step through a persistent copy made inside the step (so traced runs read it too), and
    optionally the residual after each layer's mlp write (eager only)."""

    def __init__(self, model, mesh, per_layer: bool, tap_dram: bool = True):
        self.mesh, self.buf = mesh, None
        self.layers: dict[int, list] = {}
        self.same_on_devices = True
        head = model.parts.head
        orig = head.head

        def tap(hidden):
            if self.buf is None:
                # DRAM: this persistent buffer is allocated lazily, at the peak of the first step's L1 use, so in L1 it lands 24 KB below the
                # persistent stack and later overlaps the gdn_step's static CBs (S3 root cause of the "L1 clash" with the L1 GDN aux)
                mc = ttnn.DRAM_MEMORY_CONFIG if tap_dram else hidden.memory_config()
                self.buf = fp.allocate(tuple(hidden.shape), hidden.dtype, hidden.layout, mesh, mc)
            ttnn.copy(hidden, self.buf)
            return orig(hidden)

        head.head = tap
        if per_layer:
            for idx, layer in zip(model.layer_ids, model.layers):
                self._wrap(layer, idx)

    def _wrap(self, layer, idx):
        orig = layer.hc_write

        def hc_write(which, reduced, R, coef):
            out = orig(which, reduced, R, coef)
            if which == "mlp":
                ds = all_devs(out)
                self.same_on_devices &= all(torch.equal(ds[0], d) for d in ds[1:])
                self.layers.setdefault(idx, []).append(ds[0].float().reshape(4, 32, -1))
            return out

        layer.hc_write = hc_write

    def hidden(self):
        ds = all_devs(self.buf)
        self.same_on_devices &= all(torch.equal(ds[0], d) for d in ds[1:])
        return ds[0].float().reshape(32, -1)


class SeamTap(M.Hooks):
    """Wraps the ring hooks: records every all-reduce's per-device partials and the reduced result (eager only; reads force a sync)."""

    def __init__(self, inner, store):
        self.inner, self.store = inner, store

    def allreduce(self, partial, seam):
        parts = [ttnn.to_torch(x).float().reshape(32, -1) for x in ttnn.get_device_tensors(partial)]
        red = self.inner.allreduce(partial, seam)
        r = [ttnn.to_torch(x).float().reshape(32, -1) for x in ttnn.get_device_tensors(red)]
        self.store.append(dict(layer=seam.layer, block=seam.block, parts=parts, reduced=r))
        return red

    def candidate_gather(self, candidates, seam):
        return self.inner.candidate_gather(candidates, seam)


def round_half_away_bf16(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 values (as fp32) with ties rounded AWAY from zero: what the device's bf16 add does (S2: 99.5 % of the elements of the pair's
    all_reduce equal this, 88 % equal round-to-nearest-even)."""
    bits = x.float().contiguous().view(torch.int32)
    return ((bits + 0x8000) & ~0xFFFF).view(torch.float32)


def round_dev_bf16(x: torch.Tensor) -> torch.Tensor:
    """Closer model of the device's bf16 add than half-away (S2 on the pair, 2.1 M elements): the exact sum rounds UP in magnitude iff its fraction of
    one bf16 ulp is >= 7/16 (not 1/2): 0.23 % of the elements differ from the device (half-away: 0.45 %, RNE: 12 %); the rest is operand alignment
    with an exponent gap >= 3."""
    bits = x.float().contiguous().view(torch.int32)
    return ((bits + 0x9000) & ~0xFFFF).view(torch.float32)


def make_host_reduce(kind: str, layers=None):
    """``lockstep_step`` reduce: ``rne`` = M.host_sum_reduce (fp32 sum, one RNE rounding); ``half_away`` = the device's tie rule; ``chain_half_away`` =
    the ring order ((p0 + p1) + p2) + p3, each add rounded half-away to bf16 (a model of the 1x4 ring's reduce-scatter, to be validated).
    """
    if kind == "rne":
        return M.host_sum_reduce
    tape = None
    if kind.startswith("tape:"):  # a segment replays only the seams of its own layers
        tape = iter([t for t in torch.load(OUT / f"{kind[5:]}.pt")["seams"] if layers is None or t["layer"] in layers])

    def reduce(payloads, seam):
        xs = [ttnn.to_torch(p).float() for p in payloads]
        if (
            tape is not None
        ):  # teacher forcing: the mesh run's own reduced values (same seam order), so any difference left is the slice compute
            t = next(tape)
            assert (t["layer"], t["block"]) == (seam.layer, seam.block), (
                t["layer"],
                t["block"],
                seam.layer,
                seam.block,
            )
            tot = t["reduced"][0].reshape(xs[0].shape)
            return [
                ttnn.from_torch(
                    tot.bfloat16(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=p.device(),
                    memory_config=p.memory_config(),
                )
                for p in payloads
            ]
        rnd = round_dev_bf16 if kind.endswith("dev") else round_half_away_bf16
        if not kind.startswith("chain"):
            tot = rnd(sum(xs))
        else:
            tot = xs[0]
            for x in xs[1:]:
                tot = rnd(tot + x)
        tt = tot.bfloat16()
        return [
            ttnn.from_torch(
                tt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=p.device(), memory_config=p.memory_config()
            )
            for p in payloads
        ]

    return reduce


def make_tokens(a):
    g = torch.Generator().manual_seed(a.seed)
    return torch.randint(0, CFG.vocab_size, (32, 256), generator=g)[
        :, : a.steps
    ]  # a prefix of one fixed table: runs of different lengths agree


def run_steps(model, taps, tokens, steps, rec, tag, mesh=None, gather_dev0=True):
    d = dict(hidden=[], tokens=[], cand=[], wall_ms=[], host_ms=[], traced=[])
    model.reset_state()
    for pos in range(steps):
        r = model.step(tokens[:, pos], pos)
        d["hidden"].append(taps.hidden())
        d["tokens"].append(r.tokens.clone())
        c = model._cand
        d["cand"].append((dev0(c) if gather_dev0 else ttnn.to_torch(c)).float().reshape(32, -1).clone())
        d["wall_ms"].append(round(r.wall_s * 1e3, 3))
        d["host_ms"].append(round(r.host_s * 1e3, 3))
        d["traced"].append(bool(r.traced))
        rec(ev="step", tag=tag, pos=pos, wall_ms=d["wall_ms"][-1], host_ms=d["host_ms"][-1], traced=r.traced)
    d["layers"] = {i: torch.stack(v) for i, v in taps.layers.items()}
    d["same_on_devices"] = taps.same_on_devices
    return d


def l1_view(mesh) -> dict:
    try:
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        return dict(
            l1_allocated_per_bank=mv.total_bytes_allocated_per_bank, l1_free_per_bank=mv.total_bytes_free_per_bank
        )
    except Exception as e:  # noqa: BLE001
        return dict(l1_err=str(e)[:100])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mesh", "lockstep", "compare"])
    ap.add_argument(
        "--layer-ids", default="0,3", help="comma list of backbone layers (0 = GDN, 3 = QSA); 'all' = 0..39"
    )
    ap.add_argument(
        "--chips", default="0,1", help="converter slices, one per mesh device (the pair run holds slices 0,1)"
    )
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--traced", action="store_true", help="mesh: also a traced pass (fresh model) after the eager one")
    ap.add_argument("--no-eager", action="store_true", help="mesh: only the traced pass")
    ap.add_argument("--tap-layers", action="store_true", help="residual after every layer (eager pass)")
    ap.add_argument(
        "--host-reduce",
        default="rne",
        help="lockstep: the host sum's rounding: rne | half_away | dev | chain_half_away | chain_dev | tape:<label> (replay the reduced values of <label>.pt, a mesh run with --tap-seams)",
    )
    ap.add_argument(
        "--tap-seams", action="store_true", help="eager: every all-reduce's per-device partials and reduced result"
    )
    ap.add_argument(
        "--seg", default=None, help="lockstep: only layers A:B (4 slice models of all 40 layers do not fit one chip)"
    )
    ap.add_argument(
        "--rin",
        default=None,
        help="lockstep --seg A:B (A > 0): the mesh dump (label) whose layers[A-1] tap is the segment's input residual",
    )
    ap.add_argument("--l1-small", type=int, default=4096, help="mesh: l1_small_size (CCL semaphores)")
    ap.add_argument(
        "--ring-devices", type=int, default=0, help="override ModelOptions.ring_devices (default: number of chips)"
    )
    ap.add_argument(
        "--hooks",
        default="ring",
        choices=["ring", "identity"],
        help="mesh: identity = no CCL (timing baseline of the 4 slices running concurrently; numbers meaningless)",
    )
    ap.add_argument(
        "--tap-mc",
        default="dram",
        choices=["dram", "hidden"],
        help="mesh: memory config of the persistent final-hidden tap buffer",
    )
    ap.add_argument("--dump-l1-on-error", action="store_true")
    ap.add_argument(
        "--reduce-out", default="dram", choices=["dram", "input"], help="mesh: memory config of the all_reduce output"
    )
    ap.add_argument(
        "--fabric",
        default="1d",
        choices=["1d", "ring"],
        help="mesh: 1d = FABRIC_1D + Linear (pair), ring = FABRIC_1D_RING + Ring (1x4)",
    )
    ap.add_argument("--fused-trace", action="store_true")
    ap.add_argument("--replay-reps", type=int, default=20)
    ap.add_argument("--seam-rows", type=int, default=12)
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    a = ap.parse_args()
    label = a.label or f"{a.mode}"
    OUT.mkdir(parents=True, exist_ok=True)
    jl = OUT / f"{label}.jsonl"

    def rec(**k):
        k.setdefault("label", label)
        line = json.dumps(k, default=str)
        print(line, flush=True)
        with open(jl, "a") as f:
            f.write(line + "\n")

    if a.mode == "compare":
        return compare(a, rec)
    rec(ev="args", **vars(a), visible=os.environ.get("TT_VISIBLE_DEVICES"))
    chips = [int(c) for c in a.chips.split(",")]
    layer_ids = list(range(CFG.num_hidden_layers)) if a.layer_ids == "all" else [int(x) for x in a.layer_ids.split(",")]
    if a.seg:
        layer_ids = list(range(*map(int, a.seg.split(":"))))
    tokens = make_tokens(a)
    if a.mode == "mesh":
        run_mesh(a, chips, layer_ids, tokens, rec)
    else:
        run_lockstep(a, chips, layer_ids, tokens, rec, label)


def options(a, chips, traced):
    return M.ModelOptions(
        split_trace=not a.fused_trace,
        use_trace=traced,
        ring_devices=a.ring_devices or len(chips),
        warm_calls=1,
        share_qsa_inputs=True,
    )


def run_mesh(a, chips, layer_ids, tokens, rec):
    ring = a.fabric == "ring"  # the 1x4 ring: FABRIC_1D_RING + Topology.Ring (the pair: FABRIC_1D + Linear)
    topo = ttnn.Topology.Ring if ring else ttnn.Topology.Linear
    rmc = ttnn.DRAM_MEMORY_CONFIG if a.reduce_out == "dram" else None
    if len(chips) > 1:  # one chip (the 1x1 control of the same build): no fabric
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if ring else ttnn.FabricConfig.FABRIC_1D)
    # CCL global semaphores are L1 buffers: without an L1_SMALL region they land mid-L1 and split the heap (the 40-layer model then dies in an op whose
    # static CB region meets the semaphore: "dataflow buffers clash with L1 buffers"); with l1_small_size they sit in L1_SMALL (probe: s3_l1_probe.py)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, len(chips)), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small
    )
    try:
        rec(ev="mesh", shape=list(mesh.shape), ids=list(mesh.get_device_ids()), chips=chips, layer_ids=layer_ids)
        modes = ([] if a.no_eager else ["eager"]) + (["traced"] if a.traced else [])
        for mode in modes:
            t0 = time.time()
            seams: list = []
            ms = msl.MeshSlices(mesh, chips)
            ms.install()
            try:
                model = M.Qwen4Model(
                    mesh, CFG, a.root, chip=chips[0], layer_ids=layer_ids,
                    layer_factory=msl.layer_factory(ms, mbd.default_layer_factory),
                    parts_factory=msl.parts_factory(ms, mbd.default_parts_factory),
                    hooks=(M.Hooks() if a.hooks == "identity" else SeamTap(M.RingHooks(cluster_axis=1, topology=topo, reduce_memory_config=rmc), seams)
                           if a.tap_seams and mode == "eager" else M.RingHooks(cluster_axis=1, topology=topo, reduce_memory_config=rmc)),
                    options=options(a, chips, mode == "traced"),
                    log=lambda s: print("  " + s, flush=True),
                )  # fmt: skip
            finally:
                ms.uninstall()
            rec(
                ev="built",
                mode=mode,
                secs=round(time.time() - t0, 1),
                uploads=ms.stats,
                variants=model.variant_count(),
                **l1_view(mesh),
            )
            taps = Taps(model, mesh, per_layer=a.tap_layers and mode == "eager", tap_dram=a.tap_mc == "dram")
            try:
                d = run_steps(model, taps, tokens, a.steps, rec, mode)
            except (
                RuntimeError
            ) as e:  # a host-side validation error (e.g. L1 clash): show what lives in L1 (device 0), then re-raise
                rec(ev="run_error", err=str(e).replace("\n", " ")[:400])
                if a.dump_l1_on_error:
                    ttnn.dump_device_memory_state(mesh, str(OUT / f"{rec_label(a)}_l1_"))
                raise
            rec(ev="run", mode=mode, stats=model.stats, same_on_devices=d["same_on_devices"])
            if mode == "traced":
                for pos in range(a.steps - 1, -1, -1):
                    try:
                        rec(ev="replay_only", pos=pos, **model.replay_only_us(pos, reps=a.replay_reps))
                        break
                    except KeyError:
                        continue
                try:
                    mv = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
                    rec(
                        ev="trace_region",
                        allocated_bytes=mv.total_bytes_allocated_per_bank * mv.num_banks,
                        variants=len(model._traces),
                    )
                except Exception as e:  # noqa: BLE001
                    rec(ev="trace_region_unavailable", err=str(e)[:150])
            d["seams"] = seams
            torch.save(d, OUT / f"{rec_label(a)}_{mode}.pt")
            model.close()
            del model, taps, ms
            gc.collect()
            ttnn.synchronize_device(mesh)
        rec(ev="verdict", ok=True)
    finally:
        msl.MeshSlices.reset_programs()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def rec_label(a):
    return a.label or a.mode


def run_lockstep(a, chips, layer_ids, tokens, rec, label):
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=16 << 20)
    try:
        t0 = time.time()
        shared = {}
        models = [
            M.Qwen4Model(mesh, CFG, a.root, chip=c, layer_ids=layer_ids, shared=shared, options=options(a, chips, False))
            for c in chips
        ]  # fmt: skip
        rec(ev="built", secs=round(time.time() - t0, 1), **l1_view(mesh))
        seg_a = seg_b = None
        r_in = None
        if (
            a.seg
        ):  # one stage "ALL" over this segment (as tests/perf/accuracy/run_acc_device.py): input residual from the mesh dump
            seg_a, seg_b = map(int, a.seg.split(":"))
            stage = M.Stage(
                "ALL", tuple(layer_ids), embed=(seg_a == 0), ple=(1 in layer_ids), head=(seg_b == CFG.num_hidden_layers),
                gdn=any(CFG.layer_types[i] == "linear_attention" for i in layer_ids),
            )  # fmt: skip
            for m in models:
                m.stages = [stage]
            if seg_a > 0:
                r_in = torch.load(OUT / f"{a.rin}.pt")["layers"][seg_a - 1]
            a.tap_layers = True
        buf = {}
        orig = models[0].parts.head.head

        def tap(hidden):
            buf["h"] = ttnn.to_torch(hidden).float().reshape(32, -1)
            return orig(hidden)

        models[0].parts.head.head = tap
        layer_taps: dict[int, list] = {}
        if a.tap_layers:
            for idx, layer in zip(models[0].layer_ids, models[0].layers):
                o = layer.hc_write

                def hc_write(which, reduced, R, coef, o=o, idx=idx):
                    out = o(which, reduced, R, coef)
                    if which == "mlp":
                        layer_taps.setdefault(idx, []).append(ttnn.to_torch(out).float().reshape(4, 32, -1))
                    return out

                layer.hc_write = hc_write
        for m in models:
            m.reset_state()
        seams: list = []

        host_reduce = make_host_reduce(a.host_reduce, layers=set(layer_ids))

        def red(payloads, seam):
            parts = [ttnn.to_torch(p).float().reshape(32, -1) for p in payloads]
            outs = host_reduce(payloads, seam)
            if a.tap_seams:
                seams.append(
                    dict(
                        layer=seam.layer,
                        block=seam.block,
                        parts=parts,
                        reduced=[ttnn.to_torch(o).float().reshape(32, -1) for o in outs],
                    )
                )
            return outs

        d = dict(hidden=[], tokens=[], cand=[], wall_ms=[])
        for pos in range(a.steps):
            t1 = time.time()
            if not a.seg:
                res = M.lockstep_step(models, tokens[:, pos], pos, reduce=red)
            else:
                tok = tokens[:, pos]
                ctxs = [M.phases(m.cfg, pos) for m in models]
                for m in models:
                    m._feed_tokens(tok)
                    m._feed_positions(pos)
                    if m.uses_ple:
                        m._feed_ple(tok)
                    if r_in is not None:
                        host_r = ttnn.from_torch(
                            r_in[pos].reshape(1, 4, 32, -1).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                        )
                        ttnn.copy_host_to_device_tensor(host_r, m.R_buf)
                M.lockstep_stage(models, 0, ctxs, reduce=red)
                res = []
                if seg_b == CFG.num_hidden_layers:
                    res = [M.StepResult(m.parts.read_tokens(m.token_row, m._cand, m.chip), pos, 0.0) for m in models]
            final = not a.seg or seg_b == CFG.num_hidden_layers
            d["hidden"].append(buf["h"] if final else None)
            d["tokens"].append(res[0].tokens.clone() if final else None)
            d["cand"].append(ttnn.to_torch(models[0]._cand).float().reshape(32, -1).clone() if final else None)
            d["wall_ms"].append(round((time.time() - t1) * 1e3, 1))
            rec(
                ev="step",
                pos=pos,
                secs=round(time.time() - t1, 2),
                tokens_equal_slices=all(torch.equal(res[0].tokens, r.tokens) for r in res) if final else None,
            )
        d["layers"] = {i: torch.stack(v) for i, v in layer_taps.items()}
        d["same_on_devices"] = True
        d["seams"] = seams
        torch.save(d, OUT / f"{label}.pt")
        rec(ev="verdict", ok=True)
    finally:
        ttnn.close_mesh_device(mesh)


def compare(a, rec):
    x, y = torch.load(OUT / f"{a.a}.pt"), torch.load(OUT / f"{a.b}.pt")
    steps = len(x["hidden"])
    rows = []
    for p in range(steps):
        if x["hidden"][p] is None or y["hidden"][p] is None:  # a non-final segment: only the layer taps are comparable
            continue
        hp = pcc(x["hidden"][p], y["hidden"][p])
        cm = pcc(x["cand"][p], y["cand"][p])
        rows.append(dict(pos=p, hidden_pcc=round(hp, 6), hidden_max_abs=float((x["hidden"][p] - y["hidden"][p]).abs().max()),
                         cand_pcc=round(cm, 6), tokens_equal=int((x["tokens"][p] == y["tokens"][p]).sum())))  # fmt: skip
        rec(ev="cmp", **rows[-1])
    lay = {}
    for i in sorted(set(x.get("layers", {})) & set(y.get("layers", {}))):
        lay[i] = [round(pcc(x["layers"][i][p], y["layers"][i][p]), 6) for p in range(steps)]
    if lay:
        rec(ev="layer_pcc", layers=lay)
    sa, sb = x.get("seams") or [], y.get("seams") or []
    for i, (u, v) in enumerate(zip(sa, sb)):
        if (u["layer"], u["block"]) != (v["layer"], v["block"]):
            rec(ev="seam_misaligned", i=i)
            break
        if i < a.seam_rows:
            rec(ev="seam", i=i, layer=u["layer"], block=u["block"],
                part_pcc=[round(pcc(p, q), 6) for p, q in zip(u["parts"], v["parts"])],
                part_maxabs=[round(float((p - q).abs().max()), 4) for p, q in zip(u["parts"], v["parts"])],
                part_norm=[round(float(q.norm()), 2) for q in v["parts"]],
                reduced_pcc=round(pcc(u["reduced"][0], v["reduced"][0]), 6))  # fmt: skip
    lmin = min((v for vals in lay.values() for v in vals), default=None)
    rec(ev="summary", a=a.a, b=a.b, steps=steps, min_hidden_pcc=min((r["hidden_pcc"] for r in rows), default=None),
        median_hidden_pcc=statistics.median(r["hidden_pcc"] for r in rows) if rows else None, min_layer_pcc=lmin,
        tokens_equal_frac=sum(r["tokens_equal"] for r in rows) / (32 * len(rows)) if rows else None,
        a_same_on_devices=x.get("same_on_devices"), b_same_on_devices=y.get("same_on_devices"))  # fmt: skip


if __name__ == "__main__":
    main()
