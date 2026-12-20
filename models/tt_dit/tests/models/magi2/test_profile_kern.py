# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Temporary (not for the PR): device profile of one full-size preview CFG step and one refiner CFG pass, untraced as
in production, with every op labelled by the model function that issued it.

Every function and method of the MAGI-2 model modules (and the moe_block ops) is wrapped to record the device
operation id at entry and exit; the profiled step's ops are then matched to the profiler's report by that id
(GLOBAL CALL COUNT >> 10). Output: $MAGI2_OUTPUT/prof_<stage>_<precision>.json (label transitions, step range, wall
times), summarized by the job's kern_prof.py. Run under `python -m tracy -p -m pytest`, one test id per process."""

from __future__ import annotations

import functools
import inspect
import json
import os
import time
import types

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import (
    eltwise_kernel,
    layer_kernels,
    layers_magi2,
    mhc_boundary,
    mhc_mix,
    mhc_stats,
    moe_magi2,
    ops_magi2,
    rf_kernels,
    transformer_magi2,
    transformer_magi2_refiner,
    window_attention_magi2,
)
from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, checkpoint_dir
from models.tt_dit.tests.models.magi2.test_performance_magi2 import MESH_PRODUCTION, TEXT_TOKENS
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import SEED

pytestmark = FULL_SIZE

MODULES = (eltwise_kernel, layer_kernels, layers_magi2, mhc_boundary, mhc_mix, mhc_stats, moe_magi2, ops_magi2,
           rf_kernels, transformer_magi2, transformer_magi2_refiner, window_attention_magi2)  # fmt: skip


class OpLabels:
    """Label transitions (device op id, label path) while `on`: ops with id >= a transition's id and below the next
    one were issued under that path."""

    def __init__(self):
        self.stack: list[str] = []
        self.events: list[tuple[int, str]] = []
        self.reads: list[int] = []  # op ids at the profiler reads inside the step (their first op's gap is not real)
        self.on = False

    def mark(self) -> None:
        if self.on:
            self.events.append((int(ttnn._ttnn.get_device_operation_id()), "/".join(self.stack)))

    def wrap(self, f, label: str):
        if getattr(f, "_op_label", None):
            return f

        @functools.wraps(f)
        def w(*a, **k):
            self.stack.append(label)
            self.mark()
            try:
                return f(*a, **k)
            finally:
                self.stack.pop()
                self.mark()

        w._op_label = label
        return w

    def install(self) -> None:
        own = {}
        for mod in MODULES:
            for name, obj in list(vars(mod).items()):
                if inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                    own[obj] = self.wrap(obj, f"{mod.__name__.rsplit('.', 1)[-1]}.{name}")
                elif inspect.isclass(obj) and obj.__module__ == mod.__name__:
                    for an, av in list(vars(obj).items()):
                        if an.startswith("__"):
                            continue
                        label = f"{obj.__name__}.{an}"
                        if isinstance(av, staticmethod):
                            setattr(obj, an, staticmethod(self.wrap(av.__func__, label)))
                        elif isinstance(av, classmethod):
                            setattr(obj, an, classmethod(self.wrap(av.__func__, label)))
                        elif inspect.isfunction(av):
                            setattr(obj, an, self.wrap(av, label))
        for mod in MODULES:  # module-level functions, wherever they were imported to
            for name, obj in list(vars(mod).items()):
                if inspect.isfunction(obj) and obj in own:
                    setattr(mod, name, own[obj])
        ops = moe_magi2.moe_ops
        proxy = types.SimpleNamespace()
        for name in dir(ops):
            if not name.startswith("_"):
                v = getattr(ops, name)
                setattr(proxy, name, self.wrap(v, f"moe_ops.{name}") if callable(v) else v)
        moe_magi2.moe_ops = proxy

    def read_point(self, mesh_device) -> None:
        """Sync and read the device profiler (its buffers hold ~1,000 programs), noting where."""
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        if self.on:
            self.reads.append(int(ttnn._ttnn.get_device_operation_id()))


def _patch_layer_reads(cls, labels: OpLabels, mesh_device) -> None:
    fwd = cls.forward

    @functools.wraps(fwd)
    def forward(self, *a, **k):
        if labels.on:
            labels.read_point(mesh_device)
        return fwd(self, *a, **k)

    cls.forward = forward


def _write(name: str, labels: OpLabels, start: int, end: int, extra: dict) -> None:
    out = os.environ.get("MAGI2_OUTPUT", ".")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"prof_{name}.json")
    with open(path, "w") as f:
        json.dump({"start": start, "end": end, "events": labels.events, "reads": labels.reads, **extra}, f)
    logger.info(f"PROFILE LABELS {name}: ops {start}..{end} ({end - start}), {len(labels.events)} events -> {path}")


@MESH_PRODUCTION
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_profile_preview_step(mesh_device, low_precision):
    tag = "low_precision" if low_precision else "lossless"
    labels = OpLabels()
    labels.install()
    _patch_layer_reads(transformer_magi2.PreviewLayer, labels, mesh_device)
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.trace = False
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS), equal_layouts=True)
    pair = PreviewSequencePair(*seqs, release_parts=True)
    pair_rows = model.prepare_run_text(pair, texts)

    def step():
        t0 = time.time()
        model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0

    warm = [step() for _ in range(3)]
    logger.info(f"PROFILE preview {tag} warm steps {[round(x, 3) for x in warm]} s")
    labels.read_point(mesh_device)
    labels.on = True
    start = int(ttnn._ttnn.get_device_operation_id())
    labels.mark()
    dt = step()
    end = int(ttnn._ttnn.get_device_operation_id())
    labels.on = False
    ttnn.ReadDeviceProfiler(mesh_device)
    logger.info(f"PROFILE preview {tag} profiled step {dt:.3f} s (synchronized per layer)")
    _write(f"preview_{tag}", labels, start, end, {"warm_s": warm, "profiled_s": dt, "tokens": [s.n for s in seqs]})


@MESH_PRODUCTION
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
@pytest.mark.parametrize("text_tokens", [TEXT_TOKENS, (2064, 429)], ids=["t2v-text", "long-text"])
def test_profile_refiner_pass(mesh_device, low_precision, text_tokens):
    tag = ("low_precision" if low_precision else "lossless") + ("" if text_tokens == TEXT_TOKENS else "_long")
    labels = OpLabels()
    labels.install()
    _patch_layer_reads(transformer_magi2_refiner.RefinerLayer, labels, mesh_device)
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_refiner(os.environ.get("MAGI2_REFINER_CACHE"))
    model, cfg = pipe.refiner, pipe.config
    (t_len, _, _), _ = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in text_tokens]
    tv = torch.randn(thw[0] * thw[1] * thw[2], cfg.z_dim, generator=gen)
    seqs = [model.sequence(thw, n) for n in text_tokens]
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    logger.info(f"refiner: latent {thw}, tokens {[s.n for s in seqs]}, K chunks {[s.k_chunk for s in seqs]}")

    def cfg_pass():
        t0 = time.time()
        dev = [model.velocity(s, r, tv) for s, r in zip(seqs, rows)]
        for s, o in zip(seqs, dev):
            s.download_video(o, cfg.z_dim)
            ttnn.deallocate(o)
        return time.time() - t0

    warm = [cfg_pass() for _ in range(2)]
    logger.info(f"PROFILE refiner {tag} warm passes {[round(x, 3) for x in warm]} s")
    labels.read_point(mesh_device)
    labels.on = True
    start = int(ttnn._ttnn.get_device_operation_id())
    labels.mark()
    dt = cfg_pass()
    end = int(ttnn._ttnn.get_device_operation_id())
    labels.on = False
    ttnn.ReadDeviceProfiler(mesh_device)
    logger.info(f"PROFILE refiner {tag} profiled pass {dt:.3f} s (synchronized per layer)")
    _write(f"refiner_{tag}", labels, start, end, {"warm_s": warm, "profiled_s": dt, "tokens": [s.n for s in seqs]})


@MESH_PRODUCTION
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_sdpa_bound_step_pcc(mesh_device, low_precision):
    """Temporary (stage 9 kern-sdpx): one full-size preview CFG step's outputs with the sink-anchored score bounds
    (layers past 40 on the fixed max) vs the same step with those layers back on the online softmax (40 limit),
    and the run-to-run reference (the same configuration twice)."""
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import SDPA_SCORE_BOUND_LIMIT, PreviewAttention

    tag = "low_precision" if low_precision else "lossless"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.trace = False
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS), equal_layouts=True)
    pair = PreviewSequencePair(*seqs, release_parts=True)
    pair_rows = model.prepare_run_text(pair, texts)

    def step():
        outs = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        return torch.cat([t.float().flatten() for o in outs for t in o])

    def pcc(a, b):
        return torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1].item()

    atts = [m for m in model._all_modules() if isinstance(m, PreviewAttention)]
    for m in atts:
        m.prepare_score_bound()
    moved = [i for i, m in enumerate(atts) if m.score_bound is not None and m.score_bound > SDPA_SCORE_BOUND_LIMIT]
    logger.info(f"SDPA BOUNDS {tag}: {[m.score_bound for m in atts]}; past 40 on the fixed max: {moved}")
    new_a, new_b = step(), step()
    for i in moved:
        atts[i].score_bound, atts[i]._sdpa_configs = None, {}
    old = step()
    logger.info(
        f"SDPA BOUND STEP PCC {tag}: new vs old {pcc(new_a, old):.6f} (max |diff| {(new_a - old).abs().max():.4g}), "
        f"new run-to-run {pcc(new_a, new_b):.6f} (bit-identical {bool(torch.equal(new_a, new_b))})"
    )
    # each precision's outputs saved; the low-precision run (after the lossless one) compares both of its own with the
    # lossless new / old (the lossless step as a reference for the low-precision change)
    out_dir = os.environ.get("MAGI2_OUTPUT", ".")
    torch.save({"new": new_a, "old": old}, os.path.join(out_dir, f"bound_step_{tag}.pt"))
    ref_path = os.path.join(out_dir, "bound_step_lossless.pt")
    if low_precision and os.path.exists(ref_path):
        ref = torch.load(ref_path)
        for rk in ("new", "old"):
            logger.info(
                f"SDPA BOUND STEP PCC vs lossless {rk}: low_precision new {pcc(new_a, ref[rk]):.6f}, "
                f"low_precision old {pcc(old, ref[rk]):.6f}"
            )
