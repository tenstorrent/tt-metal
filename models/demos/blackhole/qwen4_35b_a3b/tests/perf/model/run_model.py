# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL device runs on ONE chip (via chips.sh), real converter weights. No new kernel: only merged pieces.

  lockstep  K=4 slice models (converter chip slices 0..3) advance together, partials summed on the host at every all-reduce seam, candidates
            concatenated (the all_gather): the whole TP4 data flow of a decode step on one chip, for the first ``--layers`` decoder layers
            (0 = embedding + final mixer + head only). Compared per step with the CPU oracle (tt/model.py TextModel, original bf16 weights):
            PCC of the final mixed hidden, argmax agreement.
  trace     ONE slice model, identity hooks (its own partial stands in for the reduced one: deterministic, not meaningful): the same N steps
            eager and then traced (A | P | B variants): step outputs must be identical; steady-state wall per step and the replay-only figure.

Run:  chips.sh run b5-model -- python run_model.py lockstep --layers 3 --steps 8
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/logs")
os.environ.setdefault(
    "QWEN4_LAYER_IMPL", "/home/ttuser/ssinghal/wt/qwen4_layer0/models/demos/blackhole/qwen4_35b_a3b/ttnn/layer.py"
)


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/b5-model"


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["lockstep", "trace"])
    ap.add_argument("--layers", type=int, default=3, help="first N decoder layers (0 = head only)")
    ap.add_argument("--layer-ids", default=None, help="comma list overriding --layers, e.g. 3 (isolate one layer)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--fused-trace", action="store_true")
    ap.add_argument(
        "--tap-layers",
        action="store_true",
        help="lockstep: PCC of the residual after every layer vs the oracle layer_observer",
    )
    ap.add_argument(
        "--probe-l1", action="store_true", help="lockstep: log the L1 allocator state at every seam of the first step"
    )
    ap.add_argument("--no-share-qsa-inputs", action="store_true")
    ap.add_argument("--warm-calls", type=int, default=1)
    a = ap.parse_args()
    label = a.label or f"{a.mode}_L{a.layers}_S{a.steps}"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{label}.jsonl"

    def rec(**k):
        k.setdefault("label", label)
        line = json.dumps(k, default=str)
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")

    rec(
        ev="args",
        **vars(a),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        layer_impl=os.environ.get("QWEN4_LAYER_IMPL"),
    )
    g = torch.Generator().manual_seed(a.seed)
    tokens = torch.randint(0, CFG.vocab_size, (32, a.steps), generator=g)
    layer_ids = [int(x) for x in a.layer_ids.split(",")] if a.layer_ids else list(range(a.layers))

    oracle = None
    if a.mode == "lockstep":  # CPU oracle first (host only), so the device is held for the shortest time
        torch.set_num_threads(6)
        from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
        from models.demos.blackhole.qwen4_35b_a3b.tt.model import TextModel

        t0 = time.time()
        ck = Qwen4Checkpoint(SNAPSHOT)
        tm = TextModel(ck, ck.config)
        obs = {}
        out = tm.forward(
            tokens,
            layers=layer_ids,
            return_logits=False,
            layer_observer=(lambda i, h, ls, ax: obs.__setitem__(i, h.float().clone())) if a.tap_layers else None,
        )
        mixed = out.hidden_states.float()  # [32, S, 2048]
        head_w = ck.tensor("lm_head.weight").float()  # [V, 2048]
        logits_last = mixed[:, -1] @ head_w.t()
        oracle = dict(
            layers=obs, mixed=mixed, argmax_last=logits_last.argmax(-1), top2=logits_last.topk(2, dim=-1).values
        )
        del head_w
        rec(ev="oracle", secs=round(time.time() - t0, 1))

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    try:
        if a.mode == "lockstep":
            run_lockstep(mesh, a, layer_ids, tokens, oracle, rec)
        else:
            run_trace(mesh, a, layer_ids, tokens, rec)
    finally:
        ttnn.close_mesh_device(mesh)


def l1_view(mesh) -> dict:
    """Per-core L1 allocator state (bytes): what the persistent buffers of every model built so far hold."""
    try:
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        return dict(l1_banks=mv.num_banks, l1_total_per_bank=mv.total_bytes_per_bank, l1_allocated_per_bank=mv.total_bytes_allocated_per_bank,
                    l1_free_per_bank=mv.total_bytes_free_per_bank, l1_largest_free_per_bank=mv.largest_contiguous_bytes_free_per_bank)  # fmt: skip
    except Exception as e:  # noqa: BLE001
        return dict(l1_err=str(e)[:100])


def build_model(mesh, chip, layer_ids, a, shared=None, **opts):
    return M.Qwen4Model(
        mesh, CFG, a.root, chip=chip, layer_ids=layer_ids, shared=shared,
        options=M.ModelOptions(split_trace=not a.fused_trace, warm_calls=a.warm_calls, share_qsa_inputs=not a.no_share_qsa_inputs, **opts),
    )  # fmt: skip


def run_lockstep(mesh, a, layer_ids, tokens, oracle, rec):
    t0 = time.time()
    shared = {}  # one L1 workspace for the 4 slice models (their MoE calls never overlap)
    models = [build_model(mesh, k, layer_ids, a, shared=shared, use_trace=False) for k in range(4)]
    rec(ev="built", secs=round(time.time() - t0, 1), per_model_s=[round(m.build_s, 1) for m in models], **l1_view(mesh))
    taps = []
    orig = models[0].parts.head.head

    def tap(hidden):
        taps.append(ttnn.to_torch(hidden).float().reshape(32, -1))
        return orig(hidden)

    models[0].parts.head.head = tap
    layer_taps = {}
    if (
        a.tap_layers
    ):  # the residual after each layer's mlp write (identical on every slice: the reduced partials are shared)

        def wrap(layer, idx):
            orig_write = layer.hc_write

            def hc_write(which, reduced, R, coef):
                out = orig_write(which, reduced, R, coef)
                if which == "mlp":
                    layer_taps.setdefault(idx, []).append(ttnn.to_torch(out).float().reshape(4, 32, -1))
                return out

            layer.hc_write = hc_write

        for idx, layer in zip(layer_ids, models[0].layers):
            wrap(layer, idx)
    for m in models:
        m.reset_state()
    ok = True
    for pos in range(a.steps):
        t1 = time.time()
        red = M.host_sum_reduce
        if a.probe_l1 and pos == 0:

            def red(payloads, seam):  # noqa: E306
                rec(ev="l1_at_seam", layer=seam.layer, block=seam.block, **l1_view(mesh))
                return M.host_sum_reduce(payloads, seam)

        res = M.lockstep_step(models, tokens[:, pos], pos, reduce=red)
        dt = time.time() - t1
        same = all(torch.equal(res[0].tokens, r.tokens) for r in res)
        d = dict(
            ev="step",
            pos=pos,
            secs=round(dt, 2),
            tokens_equal_all_slices=same,
            hidden_pcc=round(pcc(taps[-1], oracle["mixed"][:, pos]), 6),
        )
        if a.tap_layers:
            d["layer_pcc"] = {
                i: round(pcc(t[-1], oracle["layers"][i][:, pos].reshape(32, 4, -1).permute(1, 0, 2)), 5)
                for i, t in layer_taps.items()
            }
        if pos == a.steps - 1:
            ref = oracle["argmax_last"]
            gap = oracle["top2"][:, 0] - oracle["top2"][:, 1]
            agree = res[0].tokens == ref
            d.update(argmax_agree=round(float(agree.float().mean()), 4), agree_users_margin_ge_2ulp=int((agree & (gap >= oracle["top2"][:, 0].abs() * 2**-6)).sum()),
                     users_margin_ge_2ulp=int((gap >= oracle["top2"][:, 0].abs() * 2**-6).sum()))  # fmt: skip
        rec(**d)
        ok &= same and d["hidden_pcc"] > 0.99
    rec(ev="verdict", ok=bool(ok))


def run_trace(mesh, a, layer_ids, tokens, rec):
    n = a.steps
    toks = torch.randint(0, CFG.vocab_size, (32, n), generator=torch.Generator().manual_seed(a.seed + 1))
    results = {}
    for mode in ("eager", "traced"):
        m = build_model(mesh, 0, layer_ids, a, use_trace=(mode == "traced"))
        rec(ev="built", mode=mode, secs=round(m.build_s, 1), variants=m.variant_count(), **l1_view(mesh))
        m.reset_state()
        outs, walls = [], []
        for pos in range(n):
            r = m.step(toks[:, pos], pos)
            outs.append((r.tokens.clone(), ttnn.to_torch(m._cand).float().reshape(32, -1).clone()))
            walls.append(
                dict(pos=pos, wall_ms=round(r.wall_s * 1e3, 2), host_ms=round(r.host_s * 1e3, 2), traced=r.traced)
            )
        results[mode] = outs
        rec(ev="run", mode=mode, stats=m.stats, walls=walls[-8:])
        if mode == "traced":
            try:
                mv = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
                rec(ev="trace_region", banks=mv.num_banks, total_bytes=mv.total_bytes_per_bank * mv.num_banks,
                    allocated_bytes=mv.total_bytes_allocated_per_bank * mv.num_banks, variants=len(m._traces))  # fmt: skip
            except Exception as e:  # noqa: BLE001
                rec(ev="trace_region_unavailable", err=str(e)[:200])
            try:
                rec(ev="replay_only", **m.replay_only_us(n - 1))
            except KeyError as e:
                rec(ev="replay_only_unavailable", err=str(e))
        m.close()
        del m
    eq = [torch.equal(x[1], y[1]) and torch.equal(x[0], y[0]) for x, y in zip(results["eager"], results["traced"])]
    fin = all(bool(torch.isfinite(c[1]).all()) for c in results["traced"])
    rec(ev="verdict", steps=n, eager_vs_traced_identical=eq, all_identical=all(eq), finite=fin, ok=all(eq) and fin)


if __name__ == "__main__":
    main()
