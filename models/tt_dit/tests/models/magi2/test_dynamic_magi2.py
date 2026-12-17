# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 dynamic length: every prompt length and reference-image set served with the programs built at load.

- `test_preview_miss_census`: which ops build a program when the preview's sequence length changes (full size, real
  weights): two CFG forwards at different lengths, the second's program builds listed per op ("CENSUS MISS").
- `test_kernels_one_build`: the MAGI-2 generic_op kernels' bit-identity tests (test_transformer_magi2) at several
  lengths in one process: every kernel builds its programs at the first length only (the lengths are runtime words).
"""

from __future__ import annotations

import collections
import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.ops_magi2 import release_pool
from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2 import test_transformer_magi2 as kt
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, GALAXY, checkpoint_dir
from models.tt_dit.tests.models.magi2.test_performance_magi2 import MESH_PRODUCTION
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import SEED


class MissCensus:
    """Program builds per op while active: every ttnn op runs through the slow runtime path, whose hooks compare the
    device's program cache entries before and after the op (a generic_op is named by its first kernel's source)."""

    def __init__(self, mesh_device):
        self.mesh_device, self.misses, self._before = mesh_device, collections.Counter(), 0

    def _name(self, op, args, kwargs) -> str:
        name = op.python_fully_qualified_name
        if name.endswith("generic_op"):
            program = args[1] if len(args) > 1 else kwargs.get("program_descriptor")
            kernels = getattr(program, "kernels", None)
            if kernels:
                name += ":" + os.path.basename(kernels[0].kernel_source)
        return name

    def _pre(self, op, args, kwargs):
        self._before = self.mesh_device.num_program_cache_entries()

    def _post(self, op, args, kwargs, output):
        new = self.mesh_device.num_program_cache_entries() - self._before
        if new > 0:
            self.misses[self._name(op, args, kwargs)] += new

    def run(self, fn):
        fast = ttnn.CONFIG.enable_fast_runtime_mode
        ttnn.CONFIG.enable_fast_runtime_mode = False
        try:
            with ttnn.register_pre_operation_hook(self._pre), ttnn.register_post_operation_hook(self._post):
                return fn()
        finally:
            ttnn.CONFIG.enable_fast_runtime_mode = fast


# (name, cond text tokens, reference images' latent (h, w)): two layouts with different row counts
CENSUS_LAYOUTS = [("t2v-766", 766, []), ("i2v-1500", 1500, [(30, 56)])]


@FULL_SIZE
@MESH_PRODUCTION
@pytest.mark.timeout(3600)
def test_preview_miss_census(mesh_device):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    results = {}
    for i, (name, n_text, ref_hw) in enumerate(CENSUS_LAYOUTS):
        texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in (n_text, 429)]
        refs = [torch.randn(a * b, cfg.z_dim, generator=gen) for a, b in ref_hw]
        special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16() if ref_hw else None
        census = MissCensus(mesh_device)

        def step():
            with pipe.layout.ccl_manager.transient_ping_pong_buffers():
                seqs = model.cfg_sequences((t_len, h, w), n_audio, (n_text, 429), ref_hw)
                pair = PreviewSequencePair(*seqs)
                rows = model.pair_text_rows([model.prepare_text(s, x, special) for s, x in zip(seqs, texts)])
                t0 = time.time()
                model.forward_cfg(pair, rows, tv, ta, 500.0, refs)
                ttnn.synchronize_device(mesh_device)
                dt = time.time() - t0
                padded = [s.padded for s in seqs]
                del pair, rows, seqs
                ttnn.synchronize_device(mesh_device)
            model.release_run_buffers()
            release_pool(pipe.layout.ccl_manager)
            return padded, dt

        before = mesh_device.num_program_cache_entries()
        padded, dt = census.run(step) if i else step()
        results[name] = {"padded": padded, "first_s": round(dt, 2),
                         "new_programs": mesh_device.num_program_cache_entries() - before}  # fmt: skip
        logger.info(f"CENSUS {name} {json.dumps(results[name])}")
        for op, n in census.misses.most_common():
            logger.info(f"CENSUS MISS {name} {op}: {n}")
    logger.info(f"CENSUS ALL {json.dumps(results)}")


@FULL_SIZE
@MESH_PRODUCTION
@pytest.mark.timeout(7200)
def test_load_warmup(mesh_device):
    """Every model loaded as a request would (refiner included), with the load-time warm-ups: their times, the program
    cache entries and the DRAM after each load ("WARM")."""
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import count_stage_programs

    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    count_stage_programs(pipe, mesh_device, dram=True)
    t0 = time.time()
    pipe.load(refine=True)
    timings = {k: round(v, 1) for k, v in pipe.timings.items()}
    logger.info(f"WARM load {time.time() - t0:.0f} s, programs {mesh_device.num_program_cache_entries()}, "
                f"timings {json.dumps(timings)}")  # fmt: skip


class GenericBuilds:
    """Wraps ttnn.generic_op: per kernel (its first kernel's source) the row counts (the first io tensor's, over all
    leading dims) of its calls and of the calls that built a program."""

    def __init__(self, mesh_device, monkeypatch):
        self.calls: dict[str, set] = collections.defaultdict(set)
        self.builds: dict[str, set] = collections.defaultdict(set)
        generic_op = ttnn.generic_op

        def counted(io, program, *args, **kwargs):
            before = mesh_device.num_program_cache_entries()
            out = generic_op(io, program, *args, **kwargs)
            name = os.path.basename(program.kernels[0].kernel_source)
            rows = math.prod(list(io[0].padded_shape)[:-1])
            self.calls[name].add(rows)
            if mesh_device.num_program_cache_entries() > before:
                self.builds[name].add(rows)
            return out

        monkeypatch.setattr(ttnn, "generic_op", counted)

    def run(self, label: str, fn, *args) -> dict:
        """fn(*args) with fresh records; returns {kernel: (call rows, build rows)}."""
        self.calls.clear()
        self.builds.clear()
        fn(*args)
        out = {k: (sorted(v), sorted(self.builds.get(k, ()))) for k, v in self.calls.items()}
        for k, (calls, built) in sorted(out.items()):
            logger.info(f"DYN {label} {k}: calls at rows {calls}, builds at {built}")
        return out


@GALAXY
@pytest.mark.timeout(1800)
def test_kernels_one_build(mesh_device, monkeypatch):
    """Each test checks its kernels bit-identical to the ttnn chains they replace (or to fp64 within its bars), at
    every length. Parametrized ones run again at a second length, which must build nothing; the ones that loop over
    lengths inside must build at their first (smallest) length only."""
    rec = GenericBuilds(mesh_device, monkeypatch)
    failures = []
    for fn, lengths in ((kt.test_layer_kernels, (928, 1888)), (kt.test_mhc_determinism, (960, 1888))):
        rec.run(f"{fn.__name__}[{lengths[0]}]", fn, mesh_device, lengths[0])
        again = rec.run(f"{fn.__name__}[{lengths[1]}]", fn, mesh_device, lengths[1])
        failures += [f"{fn.__name__}: {k} built at {b}" for k, (_, b) in again.items() if b]
    for fn in (kt.test_mhc_stats, kt.test_mhc_coef, kt.test_mhc_mix_sk):  # 928 then 1856 / 1888 rows inside
        res = rec.run(fn.__name__, fn, mesh_device)
        failures += [f"{fn.__name__}: {k} built at {b} (calls {c})" for k, (c, b) in res.items() if set(b) - {c[0]}]
    for fn in (kt.test_row_sumsq, kt.test_kcat_kernels, kt.test_norm_rope_kernels):  # correctness only
        rec.run(fn.__name__, fn, mesh_device)
    assert not failures, failures
