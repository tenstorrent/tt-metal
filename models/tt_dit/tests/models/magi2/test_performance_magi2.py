# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 times at the production size (10 s clip) with the real weights. Opt-in: MAGI2_FULL_SIZE=1; measure at 160 W.

Run: MAGI2_FULL_SIZE=1 MAGI2_CKPT=<dir> MAGI2_TEXT_ENCODER=<dir> MAGI2_DIT_CACHE=<dir> MAGI2_REFINER_CACHE=<dir>
     pytest models/tt_dit/tests/models/magi2/test_performance_magi2.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
from models.tt_dit.models.transformers.magi2.layers_magi2 import text_slots
from models.tt_dit.models.transformers.magi2.ops_magi2 import release_pool
from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
from models.tt_dit.pipelines.magi2.conditioning_magi2 import ensure_figure_tokens, normalize_prompt
from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Config, Magi2Pipeline
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, checkpoint_dir
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
    CLIP_FLOOR,
    CLIP_FLOOR_IMAGES,
    MESH,
    PROMPT,
    PROMPT2,
    SEED,
    check_frames,
    count_stage_programs,
    first_frame_pcc,
    log_dram,
    output_dir,
    ref2vid_inputs,
    write_video,
)
from models.tt_dit.utils import tensor
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

pytestmark = FULL_SIZE

TEXT_TOKENS = (18, 429)  # the test prompt's and the negative prompt's token counts
VAE_LATENT = (1, 48, 63, 68, 120)  # refined latent of a 10 s clip: 249 frames at 1920x1088
AUDIO_FRAMES = 250  # 10 s at 25 latent frames per second


# The whole run in one process: l1_small as small as the text encoder's conv1d allows (the full-size refiner's K pieces
# need the rest of L1); no trace region (the pipeline runs untraced), its DRAM goes to the models.
MESH_PRODUCTION = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        pytest.param(
            (4, 8),
            {
                **ring_params_8k_req_exact_devices,
                "trace_region_size": 0,
                "l1_small_size": GDN_CONV1D_L1_SMALL_SIZE,
            },
            id="4x8",
        )
    ],
    indirect=True,
)
RUN_PARTS = ("text_encode_s", "preview_denoise_s", "refiner_denoise_s", "vae_decode_s", "audio_decode_s")


def _text_features(gen: torch.Generator) -> list[torch.Tensor]:
    return [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_preview_step_time(mesh_device, low_precision):
    tag = "low_precision" if low_precision else "lossless"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    texts = _text_features(gen)
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    # the pipeline's layout: equal layouts, the row-split embedding's text rows
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS), equal_layouts=True)
    pair = PreviewSequencePair(*seqs, release_parts=True)
    pair_rows = model.prepare_run_text(pair, texts)
    logger.info(f"full size {cfg.seconds} s: latent {(t_len, h, w)}, audio {n_audio}, tokens {[s.n for s in seqs]}")

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        dt = time.time() - t0
        logger.info(f"full-size CFG step {dt:.3f} s (trace {model.trace})")
        return dt, out

    def measure(tag):
        res = {}
        model.trace = False
        model.release_trace()
        res["first_s"] = step()[0]  # compile, plans, per-sequence constants
        res["untraced_s"] = [step()[0] for _ in range(2)]
        ref = step()[1]
        model.trace = True
        res["capture_s"] = step()[0]
        res["traced_s"] = [step()[0] for _ in range(2)]
        out = step()[1]
        res["traced_max_diff"] = [float((a - b).abs().max()) for o1, o2 in zip(ref, out) for a, b in zip(o1, o2)]
        model.trace = False
        model.release_trace()
        logger.info(f"FULL SIZE {tag} {json.dumps(res)}")
        assert all(torch.isfinite(t).all() for o in out for t in o)
        assert max(res["traced_max_diff"]) == 0, res["traced_max_diff"]
        return res

    summary = {"seconds": cfg.seconds, "latent": [t_len, h, w], "audio_tokens": n_audio,
               "tokens": [s.n for s in seqs], tag: measure(tag)}  # fmt: skip
    logger.info(f"FULL SIZE STEP {json.dumps(summary)}")


@MESH_PRODUCTION
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
@pytest.mark.parametrize("text_tokens", [TEXT_TOKENS, (2525, 429)], ids=["t2v-text", "long-text"])
def test_refiner_pass_time(mesh_device, low_precision, text_tokens):
    tag = "low_precision" if low_precision else "lossless"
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
    logger.info(f"refiner full size: latent {thw}, tokens {[s.n for s in seqs]}, K chunks {[s.k_chunk for s in seqs]}")

    def cfg_pass():
        """As the pipeline's refiner step: both forwards queued, then both downloaded (host output: synchronous)."""
        t0 = time.time()
        dev = [model.velocity(s, r, tv) for s, r in zip(seqs, rows)]
        outs = [s.download_video(o, cfg.z_dim) for s, o in zip(seqs, dev)]
        for o in dev:
            ttnn.deallocate(o)
        return time.time() - t0, outs

    def measure(tag):
        first, _ = cfg_pass()
        passes = [cfg_pass() for _ in range(int(os.environ.get("MAGI2_REFINER_PASSES", "2")))]
        res = {"first_s": round(first, 3), "cfg_pass_s": [round(p[0], 3) for p in passes]}
        logger.info(f"REFINER CFG PASS {tag} {json.dumps(res)}")
        assert all(torch.isfinite(o).all() for o in passes[-1][1])
        return res

    summary = {"latent_thw": list(thw), tag: measure(tag)}
    logger.info(f"REFINER FULL SIZE {json.dumps(summary)}")


@MESH
@pytest.mark.timeout(900)
def test_text_encode_time(mesh_device):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT], warm_runs=3)
    logger.info(f"DECODERS TIME text {json.dumps({**pipe.timings, 'tokens': [text.shape[0], null_text.shape[0]]})}")


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_vae_decode_time(mesh_device, low_precision):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_vae()
    latent = torch.randn(VAE_LATENT, generator=torch.Generator().manual_seed(0))
    runs = []
    for _ in range(2):
        frames = pipe.decode_video(latent)
        runs.append(pipe.timings["vae_decode_s"])
    res = {"latent": list(VAE_LATENT), "frames": list(frames.shape), "load_s": pipe.timings["vae_load_s"],
           "first_s": runs[0], "warm_s": runs[1:]}  # fmt: skip
    logger.info(f"DECODERS TIME vae {'lp' if low_precision else 'lossless'} {json.dumps(res)}")
    assert frames.shape == (249, 1088, 1920, 3), frames.shape


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_audio_decode_time(mesh_device, low_precision):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    t0 = time.time()
    pipe.load_audio_decoder()
    load_s = time.time() - t0
    latent = torch.randn(1, AUDIO_FRAMES, 64, generator=torch.Generator().manual_seed(1))
    runs = []
    for _ in range(2):
        audio = pipe.decode_audio(latent)
        runs.append(pipe.timings["audio_decode_s"])
    res = {"latent_frames": AUDIO_FRAMES, "samples": list(audio.shape), "load_s": load_s, "first_s": runs[0],
           "warm_s": runs[1:]}  # fmt: skip
    logger.info(f"DECODERS TIME audio {'lp' if low_precision else 'lossless'} {json.dumps(res)}")
    assert torch.isfinite(torch.from_numpy(audio)).all()


@MESH_PRODUCTION
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_pipeline_full_size(mesh_device, low_precision, tmp_path):
    """The production run: 10 s clip, preview 896x512 x 100 steps, refiner 1920x1088 x 5, video and audio decoders.
    Two clips with different prompts in one process: the first loads the models, the second (no loads, programs
    compiled) gives the run's time. Both clips' CLIP scores must clear the floor."""
    tag = "low_precision" if low_precision else "lossless"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"), low_precision=low_precision)  # fmt: skip
    counts = count_stage_programs(pipe, mesh_device, dram=True)
    for clip, prompt in enumerate((PROMPT, PROMPT2), 1):
        pipe.timings = {}
        result = pipe(prompt, seed=SEED)
        run_s = sum(pipe.timings[k] for k in RUN_PARTS)
        logger.info(f"FULL RUN {tag} clip {clip} {json.dumps({'run_s': run_s, **pipe.timings})}")
        logger.info(f"PROGRAMS {tag} clip {clip}: program cache entries after each stage {counts}")
        log_dram(mesh_device, f"after clip {clip}")
        frames = result["video"]
        assert frames.shape == (249, 1088, 1920, 3), frames.shape
        out_dir = output_dir(tmp_path, f"full_size_{tag}_{clip}")
        write_video(frames, result["fps"], out_dir, result["audio"], result["audio_sample_rate"])
        mean = check_frames(frames, out_dir, prompt)
        assert mean >= CLIP_FLOOR, f"clip {clip}: mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"
    loads = [k for k in pipe.timings if k.endswith("_load_s")]
    assert not loads, f"the second clip loaded {loads}"


# The configurations of test_pipeline_full_size_config: mode (reference images: none, 1, 2, 4), ref_image_type,
# precision, refiner or preview only.
# refmax: the supported maximum of 896 x 896 "original" images (the most tokens per image): 4 fit the preview at full
# size with every model resident, 5 do not (test_ref_image_capacity, job 288199); Magi2Config.ref_max_tokens.
REFMAX_IMAGES = 4  # with the text encoder's prefill buffers freed after encoding (out of DRAM before: job 289076)
# ref10: 10 "original" images, the samples as <Figure 1> / <Figure 2> and 8 frames of other MAGI-2 clips
# ($MAGI2_REF_FRAMES) as <Figure 3> ... <Figure 10>
FULL_MODES = {"t2v": 0, "i2v": 1, "ref2vid": 2, "ref4": 4, "refmax": REFMAX_IMAGES, "ref10": 10}
FULL_CONFIGS = [
    (mode, kind, precision, refine)
    for mode, n in FULL_MODES.items()
    for kind in (("original",) if mode in ("t2v", "refmax", "ref10") else ("original", "square"))
    for precision in ("lossless", "low_precision")
    for refine in (True, False)
]
# Stage times; call_s minus their sum is the host's other work. Derived per-step and first-step times are not stages.
STAGE_KEYS = ("image_preprocess_s", "image_encode_s", "special_token_s", "text_encode_s", "preview_setup_s",
              "preview_denoise_s", "refiner_setup_s", "refiner_denoise_s", "vae_decode_s", "audio_decode_s")  # fmt: skip


FIRST_FRAME_PCC = 0.5


def _config_id(mode, kind, precision, refine) -> str:
    return "-".join([mode] + ([kind] if mode != "t2v" else []) + [precision, "refine" if refine else "preview"])


class _OpsProxy:
    """A stand-in for an op namespace with some ops replaced (the nanobind module's attributes are not patched)."""

    def __init__(self, ops, **overrides):
        self._ops, self.__dict__["_overrides"] = ops, overrides

    def __getattr__(self, name):
        return self._overrides.get(name) or getattr(self._ops, name)


class DramPeak:
    """The largest DRAM use per chip at the preview's high-water points (its embedding, each attention call, each MoE
    combine: the experts' output, its row index and the gathered routing live) during the first denoising step of each
    call: allocator queries on the host, no device syncs. `points`: per point (GiB used at most, largest free block at
    least)."""

    def __init__(self, mesh_device, monkeypatch):
        from models.tt_dit.models.transformers.magi2 import moe_magi2 as mm

        self.mesh_device, self.armed, self.active, self.peak, self.new_programs = mesh_device, False, False, 0.0, 0
        self.points: dict[str, list[float]] = {}
        self.dump_prefix: str | None = None  # set: a device memory dump at the first MoE combine of the next step
        for name in ("embed_rows", "ring_attention_with_sink"):
            monkeypatch.setattr(tm, name, self._probe(getattr(tm, name), name.split("_")[0]))
        combine = "moe_routed_combine_reduce_scatter"
        monkeypatch.setattr(mm, "moe_ops", _OpsProxy(mm.moe_ops, **{combine: self._probe(getattr(mm.moe_ops, combine),
                                                                                           "moe")}))  # fmt: skip
        forward_cfg = tm.Magi2PreviewTransformer.forward_cfg

        def first_step(model, *args, **kwargs):
            self.active, self.armed = self.armed, False
            before = mesh_device.num_program_cache_entries()
            try:
                return forward_cfg(model, *args, **kwargs)
            finally:
                if self.active:
                    self.new_programs = mesh_device.num_program_cache_entries() - before
                self.active = False

        monkeypatch.setattr(tm.Magi2PreviewTransformer, "forward_cfg", first_step)

    def _probe(self, fn, point: str):
        def probed(*args, **kwargs):
            if self.active:
                view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.DRAM)
                used = view.total_bytes_allocated_per_bank * view.num_banks / 2**30
                free = view.largest_contiguous_bytes_free_per_bank * view.num_banks / 2**30
                self.peak = max(self.peak, used)
                p = self.points.setdefault(point, [0.0, 1e9])
                p[0], p[1] = max(p[0], used), min(p[1], free)
                if point == "moe" and self.dump_prefix:  # layer 2's combine: the buffers live there, by size
                    logger.info(f"DRAM MOE POINT {self.dump_prefix}: used {used:.3f} GiB, largest free {free:.3f}")
                    ttnn.dump_device_memory_state(self.mesh_device, self.dump_prefix)
                    self.dump_prefix = None
            return fn(*args, **kwargs)

        return probed

    def start(self) -> None:
        """Probe the next call's first step."""
        self.armed, self.peak, self.points = True, 0.0, {}

    def summary(self) -> dict:
        return {k: {"used": round(u, 3), "largest_free": round(f, 3)} for k, (u, f) in self.points.items()}


@MESH_PRODUCTION
@pytest.mark.timeout(7200)
@pytest.mark.parametrize(("mode", "ref_image_type", "precision", "refine"), FULL_CONFIGS,
                         ids=[_config_id(*c) for c in FULL_CONFIGS])  # fmt: skip
def test_pipeline_full_size_config(mesh_device, mode, ref_image_type, precision, refine, tmp_path, monkeypatch):
    """One configuration of the pricing matrix at the production size (10 s clip): two clips in one process, the
    second the same prompt and images as the first (steady state: the first loads the models and builds the
    programs, the second must load nothing and make no program; a new prompt still builds programs for its shapes).
    Per clip a result line "MAGI2 RESULT {json}" (config, every timing, call wall time and host other time, token
    counts, DRAM, CLIP, mp4; on clip 2 also clip 1's program build per stage: first step minus steady step), also
    appended to $MAGI2_OUTPUT/results.jsonl. Reference images: the reference repo's samples (ref2vid_inputs)."""
    n_images = FULL_MODES[mode]
    low_precision = precision == "low_precision"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), config=Magi2Config(ref_image_type=ref_image_type),
                         text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"), low_precision=low_precision)  # fmt: skip
    counts = count_stage_programs(pipe, mesh_device, dram=True)
    peak = DramPeak(mesh_device, monkeypatch)
    tag = _config_id(mode, ref_image_type, precision, refine)
    results_path = os.path.join(os.environ.get("MAGI2_OUTPUT") or str(tmp_path), "results.jsonl")
    failures, clip_timings = [], {}
    if n_images:
        frames = os.environ.get("MAGI2_REF_FRAMES") if mode == "ref10" else None
        assert frames or mode != "ref10", "ref10 needs MAGI2_REF_FRAMES (a directory of 8 images)"
        # the samples' own prompts
        prompt, images = ref2vid_inputs(1, n_images, square=mode == "refmax", frames_dir=frames)
        n_tokens = len(pipe._tokenizer()([normalize_prompt(ensure_figure_tokens(prompt))])["input_ids"][0])
        logger.info(f"prompt: {n_tokens} tokens with the hint")
    else:
        # MAGI2_FULL_PROMPT=2: the second prompt (accuracy studies over inputs)
        prompt, images = (PROMPT2 if os.environ.get("MAGI2_FULL_PROMPT") == "2" else PROMPT), None
    seed = int(os.environ.get("MAGI2_SEED", SEED))  # accuracy studies over seeds
    code = "new" if hasattr(tm, "SplitText") else "base"
    # with MAGI2_SAVE_LATENT (comparing code versions): outputs tagged by the inputs and the model files
    variant = ""
    if os.environ.get("MAGI2_SAVE_LATENT"):
        from models.tt_dit.models.transformers.magi2 import moe_magi2, transformer_magi2

        digest = hashlib.sha1()
        for module in (transformer_magi2, moe_magi2):
            with open(module.__file__, "rb") as f:
                digest.update(f.read())
        variant = f"-p{os.environ.get('MAGI2_FULL_PROMPT', '1')}-s{seed}-{digest.hexdigest()[:8]}"
    for clip in (1, 2):
        pipe.timings = {}
        peak.start()
        peak.dump_prefix = f"magi2_{code}_{tag}_clip{clip}_moe_"
        programs_before = mesh_device.num_program_cache_entries()
        result = pipe(prompt, images=images, seed=seed, refine=refine)
        new_programs = mesh_device.num_program_cache_entries() - programs_before
        timings = clip_timings[clip] = dict(pipe.timings)
        build = {}
        if clip == 2:  # clip 1's program build per stage: its first step past clip 2's steady step
            t1 = clip_timings[1]
            for stage in ("preview", "refiner"):
                if f"{stage}_first_step_s" in t1:
                    build[stage] = t1[f"{stage}_first_step_s"] - timings[f"{stage}_s_per_step"]
            build["call"] = t1["call_s"] - timings["call_s"] - sum(v for k, v in t1.items() if k.endswith("_load_s"))
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        frames = result["video"]
        out_dir = output_dir(tmp_path, f"full_{tag}{variant}_{clip}")
        write_video(frames, result["fps"], out_dir, result["audio"], result["audio_sample_rate"])
        mean = check_frames(frames, out_dir, prompt)
        # the first frame copies <Figure 1> where it has the frame's shape: a 16:9 "original" image (not a square one)
        copies = n_images and mode != "refmax" and ref_image_type == "original"
        f0 = first_frame_pcc(frames, images["<Figure 1>"], pipe) if copies else None
        stages = sum(timings.get(k, 0.0) for k in STAGE_KEYS) + sum(
            v for k, v in timings.items() if k.endswith("_load_s")
        )
        line = {
            "config": tag, "mode": mode, "ref_images": n_images, "ref_image_type": ref_image_type if n_images else None,
            "precision": precision, "refine": refine, "clip": clip, "steady_state_same_inputs": True,
            **pipe.run_info, "timings": timings, "clip1_build_s": build or None,
            "stages_s": stages, "host_other_s": timings["call_s"] - stages,
            "run_s": sum(timings.get(k, 0.0) for k in RUN_PARTS),
            "dram_gib": {"preview_first_step_peak": round(peak.peak, 3), "preview_points": peak.summary(),
                         "after_call": round(view.total_bytes_allocated_per_bank * view.num_banks / 2**30, 3),
                         "largest_free": round(view.largest_contiguous_bytes_free_per_bank * view.num_banks / 2**30, 3)},
            "programs": dict(counts), "new_programs": new_programs, "first_step_new_programs": peak.new_programs,
            "clip_score": round(mean, 2), "frames": list(frames.shape),
            "first_frame_pcc": round(f0, 3) if f0 is not None else None,
            "latent_sha1": hashlib.sha1(result["video_latent"].numpy().tobytes()).hexdigest()[:16],
            "mp4": os.path.join(out_dir, "magi2_t2v_av.mp4"),
        }  # fmt: skip
        logger.info(f"MAGI2 RESULT {json.dumps(line)}")
        if os.environ.get("MAGI2_SAVE_LATENT"):  # for comparing two code versions' latents (tagged by the model file)
            inputs, code = variant.rsplit("-", 1)
            name = f"latent_{tag}{inputs}_{clip}_{code}.pt"
            torch.save(result["video_latent"], os.path.join(os.environ["MAGI2_OUTPUT"], name))
        with open(results_path, "a") as f:
            f.write(json.dumps(line) + "\n")
        if refine:
            assert frames.shape == (249, 1088, 1920, 3), frames.shape
        else:
            assert frames.shape[1:] == (pipe.config.height, pipe.config.width, 3), frames.shape
        floor = CLIP_FLOOR_IMAGES if n_images else CLIP_FLOOR
        if mean < floor:
            failures.append(f"clip {clip}: mean CLIP {mean:.2f} below floor {floor}")
        if f0 is not None and f0 < FIRST_FRAME_PCC:
            failures.append(f"clip {clip}: first frame vs <Figure 1> PCC {f0:.3f} below {FIRST_FRAME_PCC}")
        if clip == 2 and new_programs:
            failures.append(f"clip 2 made {new_programs} programs ({peak.new_programs} in the first preview step)")
    _save_memory_dumps("moe")
    assert not failures, failures
    loads = [k for k in pipe.timings if k.endswith("_load_s")]
    assert not loads, f"the second clip loaded {loads}"


@MESH_PRODUCTION
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("n_images", [0, 2], ids=["t2v", "ref2vid"])
def test_split_embed_latent(mesh_device, n_images, monkeypatch):
    """The preview's latents (100 steps, full size, lossless) with the row-split embedding and PostAdapter vs on all
    rows, same prompt, images and seed: logged (values bit-identical, max |diff|, PCC; s/step) and close. Differences:
    the embedders' fp32 sums (x @ W, then + bias as an fp32 add, vs ttnn.linear's fused bias)."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"))  # fmt: skip
    count_stage_programs(pipe, mesh_device, dram=True)
    monkeypatch.setattr(pipe, "decode_video", lambda latent: None)
    prompt, images = ref2vid_inputs(1, n_images) if n_images else (PROMPT, None)
    pipe.load(refine=False, images=bool(n_images))
    out = {}
    for c in (1, 0):  # 1: the row-split embedding / PostAdapter (production); 0: on all rows
        pipe.transformer.split_embed = bool(c)
        pipe.timings = {}
        result = pipe(prompt, images=images, seed=SEED, refine=False, decode_audio=False)
        out[c] = (result["video_latent"], result["audio_latent"], pipe.timings["preview_s_per_step"])
    pipe.transformer.split_embed = True
    for i, name in enumerate(("video", "audio")):
        a, b = out[1][i].float().flatten(), out[0][i].float().flatten()
        pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
        logger.info(f"SPLIT LATENT {n_images} images {name}: bit-identical {(a == b).float().mean().item():.6f}, "
                    f"max |diff| {(a - b).abs().max():.4g} (|x| max {b.abs().max():.3g}), PCC {pcc:.6f}; s/step "
                    f"split {out[1][2]:.3f}, all rows {out[0][2]:.3f}")  # fmt: skip
        assert pcc > 0.99, (name, pcc)


@MESH_PRODUCTION
@pytest.mark.timeout(7200)
def test_split_embed_drift(mesh_device, monkeypatch):
    """Is the split-vs-whole-row latent difference after 100 steps amplification or a bug? T2V full size, lossless,
    preview only, same prompt and seed. Variants: A whole-row (the base path), B the row-split embedding (production),
    C whole-row with the text rows from the whole sequence's input (d401b1ef5b's earlier text-embedder rows: a known
    fp32 ordering change, the noise floor). B and C each vs A: the step-1 velocity and the latent after 1, 5, 20 and
    100 steps (PCC, max |diff|); the final frames' CLIP for A and B (frames saved)."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"))  # fmt: skip
    pipe.load(refine=False)
    model = pipe.transformer
    run_text = model.prepare_run_text

    def whole_input_text(pair, feats, special=None):  # the whole sequence's [rows, 5120] through the embedder
        xs = []
        for q, f in zip(pair.seqs, feats):
            x = torch.zeros(q.n, model.pre_adapter.channels[2])
            nva = q.n_video + q.n_audio
            x[nva : nva + q.n_text, : f.shape[-1]] = f.float()
            xs.append(x)
        y = model.pre_adapter.text_embedder(pair.rows(xs), dtype=ttnn.float32)
        return ttnn.multiply(y, pair.masks[2])

    def pcc(a, b):
        a, b = a.double().flatten(), b.double().flatten()
        return torch.corrcoef(torch.stack([a, b]))[0, 1].item()

    encode = pipe.encode_prompts
    texts_seen = []

    def recorded_encode(prompts, **kw):
        out = encode(prompts, **kw)
        texts_seen.append([t.clone() for t in out])
        return out

    monkeypatch.setattr(pipe, "encode_prompts", recorded_encode)
    marks = (0, 4, 19, 99)
    runs = {}
    # both orders (the first call is the cold one), whole vs whole across calls, and the noise floor
    variants = (("B", True, run_text), ("A", False, run_text), ("C", False, whole_input_text),
                ("A2", False, run_text), ("B2", True, run_text))  # fmt: skip
    for name, split, text_fn in variants:
        model.split_embed = split
        monkeypatch.setattr(model, "prepare_run_text", text_fn)
        rec = {}

        def cb(i, v, latent, rec=rec):
            if i == 0:
                rec["v1"] = v.clone()
            if i in marks:
                rec[i] = latent.clone()

        pipe.step_callback = cb
        result = pipe(PROMPT, seed=SEED, refine=False, decode_audio=False)
        out_dir = output_dir(None, f"drift_{name}")
        rec["clip"] = check_frames(result["video"], out_dir, PROMPT)
        logger.info(f"SPLIT DRIFT {name} CLIP {rec['clip']:.2f}, frames in {out_dir}")
        runs[name] = rec
    pipe.step_callback = None
    model.split_embed = True
    monkeypatch.setattr(model, "prepare_run_text", run_text)
    # the prompt features the calls took: the same tensors (the text encoder runs once per call)
    for seen in texts_seen[1:]:
        assert all(torch.equal(a, b) for a, b in zip(texts_seen[0], seen[: len(texts_seen[0])])), "text features"
    for name, ref in (("B", "A"), ("B2", "A2"), ("A2", "A"), ("C", "A")):
        r, a = runs[name], runs[ref]
        line = {"v1": [round(pcc(r["v1"], a["v1"]), 7), float((r["v1"] - a["v1"]).abs().max())]}
        for i in marks:
            line[f"latent{i + 1}"] = [round(pcc(r[i], a[i]), 7), float((r[i] - a[i]).abs().max())]
        logger.info(f"SPLIT DRIFT {name} vs {ref} (PCC, max |diff|): {json.dumps(line)}")


@MESH_PRODUCTION
@pytest.mark.timeout(5400)
def test_moe_chunk_speed(mesh_device, monkeypatch):
    """The steady preview CFG step (untraced, lossless, real weights, the pipeline's layout) per MoE row chunk size
    (0: all rows at once) and whole-row vs split embedding, for T2V and 10 original-size images: s/step and DRAM at
    the MoE peak (DramPeak), the speed / memory trade of the chunk size."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    probe = DramPeak(mesh_device, monkeypatch)
    results = {}
    for name, n_text, ref_hw in (("t2v", 18, []), ("ref10", 2100, [(30, 56)] * 10)):
        texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in (n_text, 429)]
        refs = [torch.randn(a * b, cfg.z_dim, generator=gen) for a, b in ref_hw]
        special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16() if ref_hw else None
        for chunk, split in ((2048, True), (4096, True), (8192, True), (0, True), (0, False)):
            model.block.moe_chunk_rows, model.split_embed = chunk, split
            key = f"{name} chunk {chunk} split {split}"
            try:
                with pipe.layout.ccl_manager.transient_ping_pong_buffers():
                    seqs = model.cfg_sequences((t_len, h, w), n_audio, (n_text, 429), ref_hw, equal_layouts=True)
                    pair = PreviewSequencePair(*seqs, release_parts=True)
                    rows = model.prepare_run_text(pair, texts, special)
                    times = []
                    probe.start()
                    for _ in range(4):
                        t0 = time.time()
                        model.forward_cfg(pair, rows, tv, ta, 500.0, refs)
                        ttnn.synchronize_device(mesh_device)
                        times.append(time.time() - t0)
                    padded = [s.padded for s in seqs]
                    if hasattr(rows, "release"):
                        rows.release()
                    del pair, rows, seqs
                    ttnn.synchronize_device(mesh_device)
                results[key] = {"rows": padded, "steady_s": round(min(times[1:]), 4), "dram": probe.summary()}
            finally:
                model.release_run_buffers()
                release_pool(pipe.layout.ccl_manager)
            logger.info(f"CHUNK SPEED {key} {json.dumps(results[key])}")
    model.block.moe_chunk_rows, model.split_embed = 0, True
    logger.info(f"CHUNK SPEED all {json.dumps(results)}")


# (name, cond text tokens, cond text rows, reference images' latent (h, w), reference rows, padding rows to no expert):
# the step cost by layout.
STEP_LAYOUTS = [
    ("t2v-768", 766, None, [], None, True),
    ("t2v-768-pad-routed", 766, None, [], None, False),
    ("t2v-2048", 2029, None, [], None, True),
    ("t2v-4096", 2029, 4096, [], None, True),
    ("i2v-original-2048", 2029, None, [(30, 56)], None, True),
    ("i2v-square-2048", 2029, None, [(20, 20)], None, True),
    ("i2v-original-fixed", 2029, 4096, [(30, 56)], 3137, True),
    ("i2v-original-fixed-pad-routed", 2029, 4096, [(30, 56)], 3137, False),
    ("ref2vid-square-fixed", 2029, 4096, [(20, 20)] * 2, 802, True),
]


def _expert_load(model) -> dict:
    """The routed rows per expert of the first MoE layer's last call, over the mesh: max, mean over the used experts,
    and the rows sent to no expert."""
    from models.tt_dit.models.transformers.magi2.moe_magi2 import CoreMultiHeadMoE

    moe = next(m for m in model._all_modules() if isinstance(m, CoreMultiHeadMoE))
    lay = moe.layout
    r = tensor.to_torch(moe.last_routing, mesh_axes=[None, lay.tp_axis, lay.sp_axis, None])[0, :, :, : moe.top_k]
    ids = r.to(torch.int64).flatten()
    routed = ids[ids != 0xFFFF]
    counts = torch.bincount(routed, minlength=moe.num_heads * moe.num_experts).float()
    return {"max_rows_per_expert": int(counts.max()), "mean_rows_per_used_expert": round(float(counts[counts > 0].mean()), 1),
            "unrouted_choices": int((ids == 0xFFFF).sum())}  # fmt: skip


@MESH_PRODUCTION
@pytest.mark.timeout(3600)
def test_preview_step_layouts(mesh_device):
    """The steady preview CFG step (untraced, lossless, real weights) per sequence layout: where the reference images'
    extra time goes (their tokens, the longer prompt, the reserved rows, the padding rows' expert routing)."""
    from models.tt_dit.models.transformers.magi2.moe_magi2 import CoreMultiHeadMoE

    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    moes = [m for m in model._all_modules() if isinstance(m, CoreMultiHeadMoE)]
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    results = {}
    for name, n_text, text_rows, ref_hw, ref_rows, skip_padding in STEP_LAYOUTS:
        for m in moes:
            m.skip_padding, m.keep_routing = skip_padding, True  # _expert_load: the last row chunk's routing
        texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in (n_text, 429)]
        refs = [torch.randn(a * b, cfg.z_dim, generator=gen) for a, b in ref_hw]
        special = torch.randn(len(ref_hw), 5120, generator=gen).bfloat16() if ref_hw else None
        with pipe.layout.ccl_manager.transient_ping_pong_buffers():
            seqs = model.cfg_sequences((t_len, h, w), n_audio, (n_text, 429), ref_hw, text_rows=(text_rows, None),
                                       ref_rows=ref_rows, equal_layouts=True)  # fmt: skip
            pair = PreviewSequencePair(*seqs, release_parts=True)
            rows = model.prepare_run_text(pair, texts, special)
            times = []
            for _ in range(4):
                t0 = time.time()
                model.forward_cfg(pair, rows, tv, ta, 500.0, refs)
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t0)
            padded, tokens = [s.padded for s in seqs], [s.n for s in seqs]
            load = _expert_load(model)
            del pair, rows, seqs
            ttnn.synchronize_device(mesh_device)
        model.release_run_buffers()
        release_pool(pipe.layout.ccl_manager)
        results[name] = {"tokens": tokens, "padded": padded, "first_s": round(times[0], 2),
                         "steady_s": round(min(times[1:]), 4), **load}  # fmt: skip
        logger.info(f"STEP LAYOUT {name} {json.dumps(results[name])}")
    for m in moes:
        m.skip_padding, m.keep_routing = True, False
    logger.info(f"STEP LAYOUTS {json.dumps(results)}")


@MESH_PRODUCTION
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("chunk_rows", [0])
def test_ref_image_capacity(mesh_device, monkeypatch, chunk_rows):
    """The most 896 x 896 "original" reference images (56 x 56 latent, 3,137 rows each) whose preview step fits at full
    size, lossless, with every model resident (the pipeline's load, refiner included), prompt rows 4,096, the
    pipeline's layout (equal layouts, row-split text): two CFG steps per count, from 4 up in steps of 2 until a step
    fails (out of memory or an op limit), DRAM per count (at the probes and after: the slope per row)."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    count_stage_programs(pipe, mesh_device, dram=True)
    pipe.load(refine=True)
    model, cfg = pipe.transformer, pipe.config
    model.block.moe_chunk_rows = chunk_rows  # the MoE layers' row chunk (0: all rows at once)
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in (2525, 429)]
    side = 56
    gib = lambda v: v * 1.0 / 2**30  # noqa: E731
    probe = DramPeak(mesh_device, monkeypatch)
    fits = 0
    for n in range(4, 41, 2):
        refs = [torch.randn(side * side, cfg.z_dim, generator=gen) for _ in range(n)]
        special = torch.randn(n, 5120, generator=gen).bfloat16()
        peak = [0.0, 1e9]
        try:
            with pipe.layout.ccl_manager.transient_ping_pong_buffers():
                seqs = model.cfg_sequences((t_len, h, w), n_audio, (2525, 429), [(side, side)] * n,
                                           text_rows=(4096, None), ref_rows=n * (1 + side * side),
                                           equal_layouts=True)  # fmt: skip
                pair = PreviewSequencePair(*seqs, release_parts=True)
                rows = model.prepare_run_text(pair, texts, special)
                times = []
                probe.start()
                for _ in range(2):
                    t0 = time.time()
                    model.forward_cfg(pair, rows, tv, ta, 500.0, refs)
                    ttnn.synchronize_device(mesh_device)
                    times.append(time.time() - t0)
                    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
                    peak = [
                        max(peak[0], gib(view.total_bytes_allocated_per_bank * view.num_banks)),
                        min(peak[1], gib(view.largest_contiguous_bytes_free_per_bank * view.num_banks)),
                    ]
                padded = [s.padded for s in seqs]
                if hasattr(rows, "release"):
                    rows.release()
                del pair, rows, seqs
                ttnn.synchronize_device(mesh_device)
        except Exception as e:  # out of memory or an op limit: the count before is the maximum
            logger.info(f"REF CAPACITY chunk {chunk_rows} {n} images: failed: {str(e).splitlines()[0][:300]}")
            break
        finally:
            model.release_run_buffers()
            release_pool(pipe.layout.ccl_manager)
        fits = n
        log_dram(mesh_device, f"after {n} images")
        logger.info(f"REF CAPACITY chunk {chunk_rows} {n} images: rows {padded}, step {times}, peak in the step {probe.peak:.2f} GiB "
                    f"{json.dumps(probe.summary())}, after it {peak[0]:.2f} GiB used, largest free {peak[1]:.2f}")  # fmt: skip
    logger.info(f"REF CAPACITY chunk {chunk_rows} max {fits} images of {side} x {side}")


# (cond prompt tokens, its reserved text rows (None: the text bucket), K chunk of the cond sequence's window attention
# (None: the smallest that fits)); the uncond is the 429-token negative prompt in its own bucket.
REFINER_TEXT_CASES = [
    (18, None, None),
    (18, None, 512),
    (766, None, None),
    (2048, 2048, None),
    (2048, 2048, 512),
    (2525, 2560, None),
    (2525, 4096, None),
    (2525, 8192, None),
    (7000, 8192, None),
]


@MESH_PRODUCTION
@pytest.mark.timeout(3600)
def test_refiner_text_cost(mesh_device):
    """The refiner CFG pass (lossless) by prompt length, reserved text blocks and K chunk: what a long prompt costs
    (the text queries attend every key; the reserve pads them) and what the 512-row K chunk costs. The first pass of
    each new shape is its program build (kernels from the disk cache)."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    pipe.load_refiner(os.environ.get("MAGI2_REFINER_CACHE"))
    model, cfg = pipe.refiner, pipe.config
    (t_len, _, _), _ = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    tv = torch.randn(thw[0] * thw[1] * thw[2], cfg.z_dim, generator=gen)
    results = []
    for n_text, text_rows, k_chunk in REFINER_TEXT_CASES:
        texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in (n_text, 429)]
        with pipe.layout.ccl_manager.transient_ping_pong_buffers():
            seqs = [model.sequence(thw, n_text, text_rows), model.sequence(thw, 429)]
            if k_chunk:
                assert k_chunk >= seqs[0].k_chunk
                seqs[0].k_chunk = k_chunk
            rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
            times = []
            for _ in range(3):
                t0 = time.time()
                dev = [model.velocity(s, r, tv) for s, r in zip(seqs, rows)]
                for s, o in zip(seqs, dev):
                    s.download_video(o, cfg.z_dim)
                    ttnn.deallocate(o)
                times.append(time.time() - t0)
            case = {"n_text": n_text, "text_blocks": len(seqs[0].rows.side_local), "k_chunk": seqs[0].k_chunk,
                    "rows_per_shard": seqs[0].rows.rows_per_shard, "first_s": round(times[0], 2),
                    "pass_s": round(min(times[1:]), 3)}  # fmt: skip
            del rows, seqs
            ttnn.synchronize_device(mesh_device)
        release_pool(pipe.layout.ccl_manager)
        results.append(case)
        logger.info(f"REFINER TEXT {json.dumps(case)}")
    logger.info(f"REFINER TEXT ALL {json.dumps(results)}")


def _tensor_bytes(t) -> int:
    """Bytes per device of a device tensor (its first device's padded shape)."""
    dev = ttnn.get_device_tensors(t)[0]
    size = {ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4, ttnn.bfloat8_b: 1.0625}.get(t.dtype, 2)
    return int(math.prod(dev.padded_shape) * size)


def _live_device_tensors() -> dict[int, tuple]:
    """id -> (shape, dtype, bytes per device, holder) of the live device tensors held in Python containers (ttnn
    tensors are not tracked by the garbage collector themselves: found through the dicts, lists and tuples)."""
    import gc

    out, errors = {}, set()

    def add(t, holder):
        if id(t) in out:
            return
        try:
            if t.is_allocated() and t.storage_type() == ttnn.StorageType.DEVICE:
                out[id(t)] = (tuple(t.shape), str(t.dtype), _tensor_bytes(t), holder)
        except Exception as e:  # noqa: BLE001
            errors.add(type(e).__name__ + ": " + str(e).splitlines()[0][:120])

    for o in gc.get_objects():
        try:  # lazy modules' dicts and the like can raise on access
            if type(o) is dict:
                for k, v in list(o.items()):
                    if type(v) is ttnn.Tensor:
                        add(v, f"dict[{str(k)[:40]}]")
            elif type(o) in (list, tuple):
                for v in o:
                    if type(v) is ttnn.Tensor:
                        add(v, type(o).__name__)
        except Exception:  # noqa: BLE001
            continue
    if errors:
        logger.info(f"REFINER MEMORY tensor scan errors: {sorted(errors)[:5]}")
    return out


def _save_memory_dumps(stage: str = "sample") -> None:
    """Copies the device memory dumps (`ttnn.dump_device_memory_state`, under <logs dir>/generated/reports) to
    $MAGI2_OUTPUT/memory."""
    import glob
    import shutil

    out = os.path.join(os.environ.get("MAGI2_OUTPUT", "/tmp"), "memory")
    os.makedirs(out, exist_ok=True)
    roots = {os.environ.get("TT_METAL_LOGS_PATH", ""), os.environ.get("TT_METAL_HOME", ""), os.getcwd()}
    for root in filter(None, roots):
        for f in glob.glob(os.path.join(root, "**", f"magi2_*{stage}_*.csv"), recursive=True):
            shutil.copy(f, out)
    logger.info(f"REFINER MEMORY dumps: {sorted(os.listdir(out))}")


def _ccl_caches(ccl) -> dict:
    """GiB per device held by a CCLManager's persistent caches."""
    out = {}
    for name, value in vars(ccl).items():
        tensors = []

        def walk(v):
            if isinstance(v, ttnn.Tensor):
                tensors.append(v)
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)

        walk(value)
        live = [t for t in tensors if t.is_allocated()]
        if live:
            out[name] = round(sum(_tensor_bytes(t) for t in live) / 2**30, 3)
    return out


@MESH_PRODUCTION
@pytest.mark.timeout(3600)
def test_refiner_memory_after_preview(mesh_device):
    """What the preview leaves on device for the refiner (live Python tensors made during sample, DRAM), and whether
    the long-prompt refiner (2,525 tokens: 32 text blocks, 512-row K chunks) fits after it. Two preview steps."""
    import gc

    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import ref2vid_inputs

    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    pipe.config.num_inference_steps = 2
    pipe.refiner_config.num_inference_steps = 2
    pipe.load(refine=True, images=True)
    log_dram(mesh_device, "after load")
    prompt, images = ref2vid_inputs(2, 1)  # the reference sample 1: 2,525 tokens with the hint
    refs = pipe.encode_images(images)
    from models.tt_dit.pipelines.magi2.conditioning_magi2 import ensure_figure_tokens, special_tokens

    prompt = ensure_figure_tokens(prompt)
    text, null_text = pipe.encode_prompts([prompt, NEGATIVE_PROMPT])
    refs.special = special_tokens(pipe._tokenizer(), prompt, refs.figure_ids, text, pipe.config.text_max_length)
    gc.collect()
    before = _live_device_tensors()
    log_dram(mesh_device, "before sample")
    ttnn.dump_device_memory_state(mesh_device, "magi2_before_sample_")
    latent, _ = pipe.sample(text, null_text, seed=SEED, refs=refs)
    gc.collect()
    log_dram(mesh_device, "after sample")
    ttnn.dump_device_memory_state(mesh_device, "magi2_after_sample_")
    _save_memory_dumps()
    new = {k: v for k, v in _live_device_tensors().items() if k not in before}
    total = sum(v[2] for v in new.values())
    logger.info(f"REFINER MEMORY live tensors made in sample: {len(new)}, {total / 2**30:.3f} GiB per device")
    for v in sorted(new.values(), key=lambda v: -v[2])[:20]:
        logger.info(f"REFINER MEMORY   {v}")
    logger.info(f"REFINER MEMORY ccl caches (GiB per device): preview {_ccl_caches(pipe.layout.ccl_manager)}, "
                f"vae {_ccl_caches(pipe.vae_ccl)}")  # fmt: skip
    # refine after the preview with prompts of 766 (T2V), 2,048 (the last 256-row K chunk, 65,536 rows per shard),
    # 2,048 with 512-row K chunks forced (65,536 rows) and 2,049 tokens (512-row K chunks, 66,560 rows): K chunk vs rows
    import traceback

    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as tr

    gen = torch.Generator().manual_seed(3)
    k_chunk = tr.window_k_chunk
    # DRAM after each step of the refiner's first layers and around the pre / post adapters (allocator queries)
    gib = lambda v: v / 2**30  # noqa: E731

    def mem():
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        return (round(gib(view.total_bytes_allocated_per_bank * view.num_banks), 3),
                round(gib(view.largest_contiguous_bytes_free_per_bank * view.num_banks), 3))  # fmt: skip

    trace_mem = []
    originals = {}
    for name in ("matmul", "all_gather", "reduce_scatter", "_ag_matmul_rows", "_mmrs_rows", "refiner_window_attention",
                 "qkv_heads_norm_rope", "add_sumsq", "swiglu7", "_text_input", "_patch_text"):  # fmt: skip
        fn = getattr(tr, name, None)
        if fn is None:
            continue
        originals[name] = fn

        def wrapped(*a, _fn=fn, _name=name, **k):
            out = _fn(*a, **k)
            if len(trace_mem) < 400:
                trace_mem.append((_name, *mem()))
            return out

        setattr(tr, name, wrapped)
    for n, force512 in ((2048, False), (2049, False), (2525, False), (7000, False)):
        txt = (torch.randn(n, 5120, generator=gen) * 0.5).bfloat16()
        tr.window_k_chunk = (lambda rows, k: 512) if force512 else k_chunk
        name = f"{n} tokens{' K 512' if force512 else ''}"
        try:
            pipe.refine(latent, txt, null_text, seed=SEED)
            logger.info(f"REFINER MEMORY refine with {name}: ok, rows {pipe.run_info.get('refiner_rows')}, "
                        f"K {pipe.run_info.get('refiner_k_chunk')}, first step {pipe.timings['refiner_first_step_s']:.2f} "
                        f"s, {pipe.timings['refiner_s_per_step']:.2f} s/step")  # fmt: skip
        except Exception as e:  # noqa: BLE001
            logger.info(f"REFINER MEMORY refine with {name}: {str(e).splitlines()[0][:300]}")
            logger.info("REFINER MEMORY traceback: " + " | ".join(
                f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)[-8:]))  # fmt: skip
        finally:
            tr.window_k_chunk = k_chunk
            logger.info(f"REFINER MEMORY trace {name} (op, used GiB, largest free GiB): {trace_mem}")
            trace_mem.clear()
        release_pool(pipe.layout.ccl_manager)
        gc.collect()
        log_dram(mesh_device, f"after refine ({name})")
    for name, fn in originals.items():
        setattr(tr, name, fn)
    # does the program cache hold the preview's leftover? (diagnostic: the next call rebuilds every program)
    mesh_device.disable_and_clear_program_cache()
    mesh_device.enable_program_cache()
    log_dram(mesh_device, "after clearing the program cache")


@MESH_PRODUCTION
@pytest.mark.timeout(3600)
def test_steady_program_miss(mesh_device):
    """Which op builds a program in a repeated call (same prompt) after a refined one: two preview steps and one
    refiner step, the second call with program cache misses forbidden (the miss raises with the op's name)."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    pipe.config.num_inference_steps = 2
    pipe.refiner_config.num_inference_steps = 1

    def l1(what):
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
        logger.info(f"PROGRAM MISS L1 {what}: allocated {view.total_bytes_allocated_per_bank} B per bank, largest free "
                    f"{view.largest_contiguous_bytes_free_per_bank}")  # fmt: skip

    refine = pipe.refine

    def logged_refine(*args, **kwargs):
        l1("before refine")
        ttnn.dump_device_memory_state(mesh_device, "magi2_before_refine_")
        out = refine(*args, **kwargs)
        l1("after refine")
        ttnn.dump_device_memory_state(mesh_device, "magi2_after_refine_")
        return out

    pipe.refine = logged_refine
    pipe(PROMPT, seed=SEED, decode_audio=False)
    _save_memory_dumps("refine")
    before = mesh_device.num_program_cache_entries()
    mesh_device.set_program_cache_misses_allowed(False)
    try:
        pipe(PROMPT, seed=SEED, decode_audio=False)
        logger.info(f"PROGRAM MISS none ({before} programs)")
    except Exception as e:  # noqa: BLE001
        logger.info(f"PROGRAM MISS {str(e).splitlines()[0][:600]}")
    finally:
        mesh_device.set_program_cache_misses_allowed(True)


@MESH_PRODUCTION
@pytest.mark.timeout(7200)
def test_refiner_uncond_layouts(mesh_device):
    """Prompts past 2,048 tokens, after the preview with every model resident: the refiner with the uncond sequence in
    its own layout (each forward's buffers freed after it) vs in the cond's (empty text blocks reserved): s/step, and
    the uncond velocity of both layouts compared (the empty blocks are masked: the same values)."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    pipe.config.num_inference_steps = 2
    pipe.refiner_config.num_inference_steps = 3
    pipe.load(refine=True)
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    latent, _ = pipe.sample(text, null_text, seed=SEED)
    log_dram(mesh_device, "after sample")
    gen = torch.Generator().manual_seed(4)
    model, cfg = pipe.refiner, pipe.config
    thw = pipe.refiner_latent_shape(latent.shape[2])
    for n in (2064, 7000):
        txt = (torch.randn(n, 5120, generator=gen) * 0.5).bfloat16()
        for equal in (False, True):
            pipe.refiner_config.equal_layouts = equal
            pipe.timings = {}
            pipe.refine(latent, txt, null_text, seed=SEED)
            t = pipe.timings
            steady = (t["refiner_denoise_s"] - t["refiner_first_step_s"]) / 2
            logger.info(f"UNCOND LAYOUT {n} tokens, equal layouts {equal}: rows {pipe.run_info['refiner_rows']}, K "
                        f"{pipe.run_info['refiner_k_chunk']}, first step {t['refiner_first_step_s']:.2f} s, steady "
                        f"{steady:.3f} s/step (steps 2-3)")  # fmt: skip
            log_dram(mesh_device, f"after refine ({n} tokens, equal layouts {equal})")
        # the uncond velocity in its own layout and in the cond's
        tokens = torch.randn(thw[0] * thw[1] * thw[2], cfg.z_dim, generator=gen)
        outs = []
        for text_rows in (None, text_slots(n)):  # one layout's buffers at a time
            with pipe.layout.ccl_manager.transient_ping_pong_buffers():
                seq = model.sequence(thw, null_text.shape[0], text_rows)
                v = model.velocity(seq, model.prepare_text(seq, null_text), tokens)
                outs.append(seq.download_video(v, cfg.z_dim))
                ttnn.deallocate(v)
                ttnn.synchronize_device(mesh_device)
                del seq
            release_pool(pipe.layout.ccl_manager)
        a, b = outs
        pcc = torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
        logger.info(f"UNCOND LAYOUT {n} tokens: uncond velocity own vs cond layout: PCC {pcc:.7f}, max diff "
                    f"{(a - b).abs().max():.3g}, equal {torch.equal(a, b)}")  # fmt: skip
    pipe.refiner_config.equal_layouts = False


@MESH_PRODUCTION
@pytest.mark.timeout(3600)
def test_text_encoder_leftover(mesh_device):
    """What the text encoder keeps on device after encoding (DRAM and the live Python-held tensors made by encode), for
    prompts in the 1,024- and 4,096-token buckets, each encoded twice."""
    import gc

    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import ref2vid_inputs

    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    pipe.load_text_encoder()
    long_prompt, _ = ref2vid_inputs(1, 4)
    for name, prompt in (("766 tokens", PROMPT), ("2,064 tokens", ensure_figure_tokens(long_prompt))):
        for i in range(2):
            gc.collect()
            before = _live_device_tensors()
            log_dram(mesh_device, f"before encode {name} #{i + 1}")
            pipe.encode_prompts([prompt])
            gc.collect()
            log_dram(mesh_device, f"after encode {name} #{i + 1}")
            new = {k: v for k, v in _live_device_tensors().items() if k not in before}
            logger.info(f"TEXT LEFTOVER {name} #{i + 1}: {len(new)} new live tensors, "
                        f"{sum(v[2] for v in new.values()) / 2**30:.3f} GiB per device")  # fmt: skip
            for v in sorted(new.values(), key=lambda v: -v[2])[:15]:
                logger.info(f"TEXT LEFTOVER   {v}")
    ccl = getattr(pipe.text_encoder.model, "tt_ccl", None)
    if ccl is not None:
        logger.info(f"TEXT LEFTOVER text encoder CCL object {type(ccl).__name__}: "
                    f"{sorted(k for k in vars(ccl) if 'buffer' in k or 'cache' in k)}")  # fmt: skip
