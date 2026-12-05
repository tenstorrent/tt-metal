# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Greedy decode demo of ``Qwen4Model`` (B=32, one token per step for every user).

    chips.sh run <task> -- python demo/decode_demo.py --layers 4 --new-tokens 40            # 1 chip, identity all-reduce (timing only)
    chips.sh run <task> -- python demo/decode_demo.py --ring --new-tokens 128               # 1x4 mesh, ttnn CCL hooks (NOT TESTED: needs the ring)

Prompts are fed token by token through decode steps ("prefill by decode"; a real prefill is a later tier), so every lane is at the same
position. ``--prompts-file`` is a json list of token-id lists (the Qwen4 tokenizer needs ``xgrammar``; text prompts only when it loads).
Without it, 32 random prompts of ``--prompt-len`` ids are used. With the identity hook one chip's partial stands in for the all-reduced
one, so the generated ids are NOT meaningful: the run measures the per-chip work. The ring mode (or the lockstep harness of
tests/perf/model/run_model.py for correctness) gives the real TP4 data flow.

Defaults = the best known config, every one overridable by flag or env: ``ModelOptions.best()`` (device_feed + early_positions + ple_mode=mmap;
``QWEN4_DEVICE_FEED`` / ``QWEN4_EARLY_POSITIONS`` / ``QWEN4_PLE_MODE``), pipelined generate (``--sync`` or ``QWEN4_PIPELINED=0`` for the plain step),
torch threads 1 (``--torch-threads`` / ``QWEN4_TORCH_THREADS``), HC weights bfp8 (``QWEN4_HC_WDTYPE=bf16`` for bf16), and the model_build / base
flags (``QWEN4_MOE_FRONT``, ``QWEN4_EXPERTS_R1``, ``QWEN4_QSA_FAST``, ``QWEN4_GDN_P3``; all default ON).

Reports: wall tok/s/user over the steady (trace replay) steps, a replay-only figure (back-to-back replays, no host feeds), and the
first-call phase (eager + capture of up to 17 trace variants) separately.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"  # converter output (<root>/<unit>/<tensor>/{manifest.json, chipK.tensorbin})


def load_prompts(a):
    if a.prompts_file:
        prompts = json.load(open(a.prompts_file))
        if prompts and isinstance(prompts[0], str):  # text prompts need the tokenizer
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(SNAPSHOT, trust_remote_code=True)
            prompts = [tok.encode(p) for p in prompts]
        return prompts[: a.users]
    g = torch.Generator().manual_seed(a.seed)
    return torch.randint(0, CFG.vocab_size, (a.users, a.prompt_len), generator=g).tolist()


def replay_only(model, last_pos):
    """The replay-only figure at the latest position whose trace variants are all captured."""
    for pos in range(last_pos, -1, -1):
        try:
            return pos, model.replay_only_us(pos)
        except KeyError:
            continue
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--layers",
        type=int,
        default=CFG.num_hidden_layers,
        help="first N decoder layers (the converter root must hold them)",
    )
    ap.add_argument(
        "--users",
        type=int,
        default=32,
        help="number of prompts (1..32; the batch is always 32 lanes, the rest feed token 0)",
    )
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument(
        "--new-tokens", type=int, default=96, help="steady state starts after 36 steps (17 trace variants captured)"
    )
    ap.add_argument("--prompts-file", default=None)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-trace", action="store_true", help="eager steps only")
    ap.add_argument("--fused-trace", action="store_true", help="36 whole-step traces instead of the A|P|B split (17)")
    ap.add_argument("--trace-mb", type=int, default=256, help="trace region size per device")
    ap.add_argument(
        "--no-share-qsa-inputs",
        action="store_true",
        help="every QSA layer writes its own step inputs (A/B for the host cost)",
    )
    ap.add_argument(
        "--chip",
        type=int,
        default=0,
        help="converter chip slice (0..3) one chip runs without a ring: the experts differ per slice",
    )
    ap.add_argument(
        "--l1-small",
        type=int,
        default=0,
        help="l1_small_size of the 1x1 mesh (the b5-ringlite ring runs use 4096: same L1 heap)",
    )
    ap.add_argument("--ring", action="store_true", help="1x4 mesh + ttnn CCL hooks (written, NOT TESTED)")
    ap.add_argument(
        "--live",
        type=int,
        default=None,
        help="B live users 1..32 (rows 0..B-1, the rest dead rows feeding token 0; default env QWEN4_B, else 32)",
    )
    ap.add_argument(
        "--sync",
        action="store_true",
        help="plain step() decode instead of generate(pipelined=True) (env QWEN4_PIPELINED=0)",
    )
    ap.add_argument(
        "--torch-threads",
        type=int,
        default=int(os.environ.get("QWEN4_TORCH_THREADS", "1")),
        help="torch.set_num_threads (0 = leave): intra-op threads of the small host tensors thrash on a loaded box",
    )
    ap.add_argument("--json", default=None, help="append the summary as one json line to this file")
    a = ap.parse_args()
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    pipelined = not a.sync and os.environ.get("QWEN4_PIPELINED", "1") == "1"

    prompts = load_prompts(a)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as _mb

    gdn_p3.configure()  # before the layer module imports gdn_step (same as the default layer factory)
    print("layer impl:", _mb.layer_impl().__file__, flush=True)
    layer_ids = list(range(a.layers))
    if a.ring:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=a.trace_mb << 20)
        hooks = M.RingHooks()
    else:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small)
        hooks = None  # identity (the chip's own partial stands in for the reduced one), SliceGatherHooks when the token is fed on the device
    try:
        opts = M.ModelOptions.best(
            **({} if a.live is None else dict(live=a.live)),
            context=a.context,
            split_trace=not a.fused_trace,
            use_trace=not a.no_trace,
            share_qsa_inputs=not a.no_share_qsa_inputs,
        )
        prompts = prompts[: opts.live]  # B live users
        if hooks is None:
            hooks = M.SliceGatherHooks(a.chip) if opts.device_feed else M.Hooks()
        pipelined = pipelined and opts.device_feed and opts.use_trace and not a.fused_trace
        model = M.Qwen4Model(
            mesh,
            CFG,
            a.root,
            chip=a.chip,
            layer_ids=layer_ids,
            options=opts,
            hooks=hooks,
            log=lambda s: print("  " + s, flush=True),
        )
        print(f"built {a.layers} layers in {model.build_s:.1f}s; {len(prompts)} prompts (lengths {sorted(set(map(len, prompts)))}), "
              f"{a.new_tokens} new tokens each, {model.variant_count()} trace variants", flush=True)  # fmt: skip
        res = model.generate(prompts, a.new_tokens, pipelined=pipelined)
        t = res.timings()
        pos, rep = replay_only(model, len(res.steps) - 1) if not a.no_trace else (None, None)
        for u in range(min(4, len(prompts))):
            print(
                f"user {u}: prompt {prompts[u][:6]}{'...' if len(prompts[u]) > 6 else ''} -> {res.tokens[u][:12]}{'...' if len(res.tokens[u]) > 12 else ''}"
            )
        print(
            f"steps {t['steps']}: first-call phase (eager/capture) {t['eager_or_capture_steps']} steps, {t['eager_total_s']} s"
        )
        summary = dict(chip=a.chip, layers=a.layers, users=len(prompts), ring=a.ring, trace=not a.no_trace, pipelined=pipelined,
                       device_feed=opts.device_feed, early_positions=opts.early_positions, ple_mode=opts.ple_mode, **t)  # fmt: skip
        if "steady_median_ms" in t:
            print(f"steady state ({t['steady_steps']} replayed steps): median {t['steady_median_ms']} ms, min {t['steady_min_ms']} ms "
                  f"-> {t['tok_s_user_wall']} tok/s/user (wall, incl. host feeds + token readback), {t['tok_s_user_wall'] * 32:.0f} tok/s total")  # fmt: skip
        elif a.no_trace:
            walls = [s.wall_s for s in res.steps[3:]]
            if walls:
                med = statistics.median(walls)
                summary.update(eager_median_ms=round(med * 1e3, 2), tok_s_user_wall=round(1 / med, 2))
                print(f"eager: median {med * 1e3:.2f} ms/step -> {1 / med:.2f} tok/s/user")
        if rep:
            summary.update(
                replay_only_pos=pos, replay_only_us=rep, tok_s_user_replay_only=round(1e6 / rep["median_us"], 2)
            )
            print(f"replay-only (pos {pos}, {rep['stages']} traces back to back, median of {rep['windows']}x{rep['reps']}): {rep['median_us']} us "
                  f"(min {rep['min_us']}) -> {summary['tok_s_user_replay_only']} tok/s/user")  # fmt: skip
        print(json.dumps(summary))
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(summary) + "\n")
        model.close()
    finally:
        ttnn.close_mesh_device(mesh)
        if a.ring:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
