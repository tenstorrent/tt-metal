# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1656 spike (from task 1634's test_t1634_spike.py): Flash's ff1 and to_qkv of one block as the dense layer, as the
factored layer (LowRankColParallelLinear, wide=False) and as the factored layer with the wide intermediate (wide=True).

Op level on the 4x8 mesh, 9,728 rows a chip (the 10 s first + last request, rung 77824), real factors of the blocks
named in T1656_GROUPS. Per arm: ms a call (best of ROUNDS rounds of REPS calls, one device sync a round), relative
error and PCC against a torch float32 reference of the same input, and for the factored arms relative error and PCC
against the dense layer's device output. An arm that raises is recorded with its exception and the spike goes on
(wide=True was never run on a device before this). Records go to $T1656_OUT/spike.jsonl; a rerun skips what is there.
"""
import inspect
import json
import math
import os
import signal
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T1656_OUT", "/tmp/t1656-spike"))
FLASH = Path(os.environ.get("T1656_FLASH", "."))
ROWS = int(os.environ.get("T1656_ROWS", "9728"))
END = float(os.environ.get("T1656_END", "0"))
REPS, ROUNDS, CHECK_ROWS = 8, 3, 512
TP_AXIS, SP_AXIS = 0, 1
HID, INNER, FFN = 5376, 7168, 14336
LIMIT = {"ff1": 1664, "qkv": 1024}  # the pipeline keeps a layer factored up to this padded rank (_FACTORED_LAYERS)
# block 11: the median rank of task 1634's spike (ff1 384, to_qkv 1024); block 1 ff1 (1664) and block 10 to_qkv (1024)
# are the widest the pipeline keeps factored
GROUPS = [
    (k, int(b))
    for k, b in (g.split(":") for g in os.environ.get("T1656_GROUPS", "ff1:11,qkv:11,ff1:1,qkv:10").split(","))
]
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _factors(block, name):
    from safetensors import safe_open

    index = json.loads((FLASH / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    out = []
    for part in ("down", "up"):
        key = f"transformer_blocks.{block}.{name}.{part}.weight"
        with safe_open(str(FLASH / index[key]), "pt") as f:
            out.append(f.get_tensor(key).float())
    return out  # down [r, in], up [out, r]


def _group_weights(kind, block):
    if kind == "ff1":
        d, u = _factors(block, "ff.net.0.proj")
    else:
        pairs = [_factors(block, f"attn.{n}") for n in ("to_q", "to_k", "to_v")]
        d = torch.cat([p[0] for p in pairs], 0)
        u = torch.block_diag(*[p[1] for p in pairs])
    r = d.shape[0]
    R = math.ceil(r / 128) * 128
    D = torch.zeros(R, d.shape[1])
    D[:r] = d
    U = torch.zeros(u.shape[0], R)
    U[:, :r] = u
    return r, R, D, U


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _rel(a, b):
    return float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30))


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t1656_spike(mesh_device):
    from models.tt_dit.layers import linear as lin
    from models.tt_dit.models.transformers.minimax_h3.agmm_config import agmm_kwargs, agmm_pins
    from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.utils.tensor import typed_tensor_2dshard

    assert tuple(mesh_device.shape) == (4, 8)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "spike.jsonl"
    seen = {}
    if log.exists():
        for line in log.read_text().splitlines():
            rec = json.loads(line)
            if not rec.get("started"):
                seen[rec["arm"]] = rec

    def record(rec):
        if not rec.get("started"):
            seen[rec["arm"]] = rec
        rec = {**rec, "tree": os.environ.get("T1656_SHA"), "job": os.environ.get("T1656_JOB")}
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[t1656] {json.dumps(rec)}", flush=True)

    full_grid = mesh_device.compute_with_storage_grid_size()
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=TP_AXIS, factor=4),
        sequence_parallel=ParallelFactor(mesh_axis=SP_AXIS, factor=8),
        cfg_parallel=None,
    )
    cfg = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    torch.manual_seed(1656)
    x_t = torch.randn(1, 1, ROWS * 8, HID)
    x = typed_tensor_2dshard(x_t, mesh_device, {SP_AXIS: 2, TP_AXIS: 3}, dtype=ttnn.bfloat16)
    xb = x_t[0, 0, :CHECK_ROWS].to(torch.bfloat16).float()
    print(f"[t1656] grid full {full_grid.x}x{full_grid.y} rows {ROWS} groups {GROUPS}", flush=True)
    has_class = hasattr(lin, "LowRankColParallelLinear")
    has_wide = has_class and "wide" in inspect.signature(lin.LowRankColParallelLinear.__init__).parameters
    print(
        f"[t1656] wide: LowRankColParallelLinear in the staged tree: {has_class}, its `wide` keyword: {has_wide}",
        flush=True,
    )

    def free(out):
        for t in out if isinstance(out, (list, tuple)) else [out]:
            ttnn.deallocate(t)

    def bench(call):
        free(call())  # compiles the programs
        ttnn.synchronize_device(mesh_device)
        rounds, host = [], []
        for _ in range(ROUNDS):
            t = time.perf_counter()
            for _ in range(REPS):
                free(call())
            host.append((time.perf_counter() - t) * 1e3 / REPS)
            ttnn.synchronize_device(mesh_device)
            rounds.append((time.perf_counter() - t) * 1e3 / REPS)
        return {"ms": round(min(rounds), 4), "host_ms": round(min(host), 4), "rounds": [round(r, 3) for r in rounds]}

    def chips(out):  # TP chips 0..3 at SP shard 0, first CHECK_ROWS rows, joined on the last dim
        parts = []
        outs = out if isinstance(out, (list, tuple)) else [out]
        per = [ttnn.get_device_tensors(t) for t in outs]
        for dev in (0, 8, 16, 24):
            for p in per:
                parts.append(ttnn.to_torch(p[dev]).float().reshape(-1, p[dev].shape[-1])[:CHECK_ROWS])
        return torch.cat(parts, -1)

    def layer_free(layer):
        for sub in (layer, getattr(layer, "down", None), getattr(layer, "up", None)):
            w = getattr(sub, "weight", None)
            if w is not None:
                try:
                    ttnn.deallocate(w.data)
                except Exception as e:  # noqa: BLE001
                    print(f"[t1656] weight free: {e!r}"[:200], flush=True)

    stopped = False
    for kind, block in GROUPS:
        if stopped:
            break
        r, R, D, U = _group_weights(kind, block)
        tag = f"{kind}_b{block}_r{R}"
        if all(f"{tag}_{a}" in seen for a in ("dense", "fac", "wide")):
            continue
        if not _room(120):
            stopped = True
            break
        W = U @ D
        h = xb @ W.T
        if kind == "ff1":
            refs = {
                "up_silu_gate": h[:, :FFN] * torch.nn.functional.silu(h[:, FFN:]),
                "gate_silu_up": h[:, FFN:] * torch.nn.functional.silu(h[:, :FFN]),
            }
            layer_kw, out_f, n_chip = {"activation_fn": "swiglu"}, FFN, 2 * FFN // 4
        else:
            refs = {"plain": h}
            layer_kw, out_f, n_chip = {"chunks": 3}, 3 * INNER, 3 * INNER // 4
        base = dict(kind=kind, block=block, rank=r, R=R, rows=ROWS, limit=LIMIT[kind], in_limit=R <= LIMIT[kind])
        mk = dict(mesh_device=mesh_device, mesh_axis=TP_AXIS, ccl_manager=ccl_manager)
        state = {}

        def arm(name, build):
            """One arm: build the layer, time it, compare its output with the float reference and the dense output.
            Whatever raises is recorded as the arm's row and the spike goes on."""
            nonlocal stopped
            full = f"{tag}_{name}"
            if stopped or (full in seen and (name != "dense" or "error" in seen[full])):
                return
            if not _room(60):
                stopped = True
                return
            timed = full not in seen  # a dense row of an earlier job: only its output is made again, for the compare
            if timed:
                record({**base, "arm": full, "started": True})
            layer = None
            try:
                layer, call = build()
                rec = {**base, "arm": full, "load1": os.getloadavg()[0]}
                if timed:
                    rec.update(bench(call))
                out = call()
                got = chips(out)
                free(out)
                rec["absmax"] = round(float(got.abs().max()), 3)
                best = max(refs, key=lambda k: _pcc(got, refs[k]))
                rec["ref"] = best
                rec["pcc_float"] = round(_pcc(got, refs[best]), 8)
                rec["rel_float"] = round(_rel(got, refs[best]), 6)
                if name == "dense":
                    state["dense"] = got
                elif "dense" in state:
                    rec["pcc_dense"] = round(_pcc(got, state["dense"]), 8)
                    rec["rel_dense"] = round(_rel(got, state["dense"]), 6)
                    rec["maxerr_dense"] = round(float((got - state["dense"]).abs().max()), 4)
                if timed:
                    record(rec)
                if name == "wide":
                    print(f"[t1656] wide: wide=True RAN on {tag}: {json.dumps(rec)[:240]}", flush=True)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - the row says what raised
                if timed:
                    record({**base, "arm": full, "error": f"{type(e).__name__}: {e}"[:600]})
                if name == "wide":
                    print(f"[t1656] wide: wide=True did NOT run on {tag}: {type(e).__name__}: {e}"[:400], flush=True)
            finally:
                if layer is not None:
                    layer_free(layer)

        def dense():
            layer = lin.ColParallelLinear(HID, out_f, bias=False, **mk, **layer_kw)
            layer.load_torch_state_dict({"weight": W})
            # the bucketed pin of this (K, N) in the default mode, as the pipeline resolves it for this request
            pins = agmm_pins(
                HID, n_chip, full_grid=full_grid, num_links=2, compute_kernel_config=cfg, dynamic_length=False
            )
            kw = agmm_kwargs(pins, HID, n_chip, ROWS, cfg)
            print(f"[t1656] {tag} dense: class pin {pins is not None}, kwargs {sorted(kw)}", flush=True)
            return layer, lambda: layer(
                x, parallel_config=parallel_config, force_transpose=False, use_persistent_buffer=False, **kw
            )

        def factored(wide):
            def build():
                # as transformer_block_minimax_h3.py builds it; `wide` is passed only when asked, so the wide=False
                # arm also runs on a class without the keyword
                if wide and not has_wide:  # never let **kwargs swallow it: that would time the wide=False layer twice
                    raise TypeError("LowRankColParallelLinear of the staged tree has no `wide` keyword")
                kw = {"wide": True} if wide else {}
                layer = lin.LowRankColParallelLinear(HID, out_f, R, **mk, compute_kernel_config=cfg, **layer_kw, **kw)
                layer.load_torch_state_dict({"down.weight": D.clone(), "up.weight": U.clone()})
                return layer, lambda: layer(x, parallel_config=parallel_config)

            return build

        try:
            arm("dense", dense)
            arm("fac", factored(False))
            arm("wide", factored(True))
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            record({**base, "arm": f"{tag}_group_error", "error": f"{type(e).__name__}: {e}"[:600]})
        del W, h, refs, D, U

    if not stopped:
        (OUT / "spike.complete").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z\n"))
    print(f"[t1656] end stopped={stopped} arms={len(seen)}", flush=True)
