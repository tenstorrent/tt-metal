# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: Ideogram 4 on a 2x4 mesh (its SP4 x TP2 preset), or with IDEOGRAM_SCRATCH_MESH=2x2 on a
2x2 one (SP2 x TP2), untraced and without a warm-up. The transformers are cut to their first
IDEOGRAM_SCRATCH_LAYERS layers (default 4) so that they fit, dropping the later layers' weights at
load. The first case compiles everything at 1024x1024, then each case runs twice, and the test
prints per run the wall time, the program-cache entries and kernel binaries it added, and the DRAM
per chip before and after. Run with an empty TT_METAL_CACHE so the kernels can be counted, and with
SCRATCH_LOG_CACHE_MISS=1 SCRATCH_MISS_SIGNAL=1 for a Python stack at every miss."""

import faulthandler
import os
import re
import signal
import sys
import time
from pathlib import Path

import pytest
import torch

import ttnn

if os.environ.get("SCRATCH_MISS_SIGNAL"):
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=False)

from ....pipelines.ideogram4 import pipeline_ideogram4
from ....pipelines.ideogram4.pipeline_ideogram4 import Ideogram4Pipeline
from ....utils import tensor
from ....utils.test import line_params, ring_params

PROMPT = os.environ.get(
    "IDEOGRAM_SCRATCH_PROMPT", "A red apple on a wooden table, with the word 'FRESH' painted on a small sign."
)
CASES = [(1024, 1024), (1152, 864), (720, 1280), (1344, 768), (896, 1152)]
# IDEOGRAM_SCRATCH_MAX_TOKENS=16384 also runs the served 2K sizes, past the 1024² warm-up.
if os.environ.get("IDEOGRAM_SCRATCH_MAX_TOKENS", "") not in ("", "1"):
    CASES += [(2048, 2048), (2720, 1536), (1536, 2720)]
STEPS_PRESET = os.environ.get("IDEOGRAM_SCRATCH_PRESET", "V4_TURBO_12")


def _check_encoder(pipe, prompt: str) -> None:
    """Compares the pipeline's text features, tap by tap, with Hugging Face's Qwen3-VL text model on
    the host. Prints the PCC of each tap against the reference hidden states at that layer's output
    and at its input, since the tap convention is not checked anywhere else."""
    import transformers
    from huggingface_hub import snapshot_download

    from ....reference.ideogram4.constants import QWEN3_VL_ACTIVATION_LAYERS
    from ....reference.ideogram4.dequant import dequant_fp8_state_dict

    feats, n_text = pipe._encode(prompt)
    layers = len(QWEN3_VL_ACTIVATION_LAYERS)
    taps = feats.float().reshape(1, n_text, -1, layers)  # feature-major: [..., f * L + l]

    root = Path(snapshot_download(os.environ["IDEOGRAM4_WEIGHTS"], local_files_only=True))
    cfg = transformers.AutoConfig.from_pretrained(root / "text_encoder")
    cfg = getattr(cfg, "text_config", cfg)
    model = transformers.Qwen3VLTextModel(cfg).to(torch.bfloat16).eval()
    from safetensors.torch import load_file

    sd = dequant_fp8_state_dict(load_file(str(root / "text_encoder" / "model.safetensors")))
    sd = {k.split("language_model.", 1)[1]: v for k, v in sd.items() if "language_model." in k}
    result = model.load_state_dict(sd, strict=False)
    print(f"ENC ref load: missing {result.missing_keys[:5]}, unexpected {result.unexpected_keys[:5]}", flush=True)

    ids = pipe._tokenize(prompt)
    with torch.no_grad():
        hidden = model(input_ids=ids, output_hidden_states=True).hidden_states  # [embeddings, layer 0, ...]
    print(f"ENC n_text {n_text}, {len(hidden)} hidden states", flush=True)
    for i, layer in enumerate(QWEN3_VL_ACTIVATION_LAYERS):
        tap = taps[..., i].flatten()
        line = []
        for name, index in (("out", layer + 1), ("in", layer)):
            if index < len(hidden):
                ref = hidden[index].float().flatten()
                line.append(f"{name} {torch.corrcoef(torch.stack([tap, ref]))[0, 1].item():.4f}")
        print(f"ENC tap {i} (layer {layer}): " + ", ".join(line) + f", tap std {tap.std().item():.3f}", flush=True)


def _kernels(root: Path) -> int:
    return sum(1 for _ in root.glob("*/kernels/*/*"))


def _dram_mb(device: ttnn.MeshDevice) -> float:
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks / 1e6


_MESH = tuple(int(n) for n in os.environ.get("IDEOGRAM_SCRATCH_MESH", "2x4").split("x"))


@pytest.mark.timeout(7000)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        (
            _MESH,
            # The BH Galaxy preset runs a Ring, as test_pipeline_class_ideogram4 opens it.
            {
                **(ring_params if _MESH == (4, 8) else line_params),
                "l1_small_size": 32768,
                "trace_region_size": 60000000,
            },
        )
    ],
    indirect=True,
)
def test_ideogram4_first_request(*, mesh_device: ttnn.MeshDevice, monkeypatch: pytest.MonkeyPatch) -> None:
    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    layers = int(os.environ.get("IDEOGRAM_SCRATCH_LAYERS", "4"))
    config_cls = pipeline_ideogram4.modeling_ideogram4.Ideogram4Config
    monkeypatch.setattr(
        pipeline_ideogram4.modeling_ideogram4,
        "Ideogram4Config",
        lambda **kw: config_cls(**{"num_layers": layers, **kw}),
    )
    # Ideogram has no 2x2 preset; on a QuietBox 2 the scratch run uses SP2 x TP2.
    monkeypatch.setitem(
        pipeline_ideogram4._PRESETS,
        (2, 2),
        {"tp": (2, 0), "sp": (2, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    )
    if os.environ.get("IDEOGRAM_SCRATCH_TP4"):
        # The 2x4 preset's TP2 overflows a Wormhole core's L1 in the fused RMS norm at the stack
        # tip, so the scratch run puts TP4 on the 4-wide axis and SP2 on the other.
        preset = {**pipeline_ideogram4._PRESETS[(2, 4)], "tp": (4, 1), "sp": (2, 0)}
        monkeypatch.setitem(pipeline_ideogram4._PRESETS, (2, 4), preset)
    load = pipeline_ideogram4._dq

    def load_first_layers(path):
        sd = load(path)
        if "transformer/" not in path:  # the text encoder keeps all its layers
            return sd
        keep = lambda k: (m := re.search(r"(?:^|\.)layers\.(\d+)\.", k)) is None or int(m.group(1)) < layers
        return {k: v for k, v in sd.items() if keep(k)}

    monkeypatch.setattr(pipeline_ideogram4, "_dq", load_first_layers)
    t0 = time.perf_counter()
    links = {"num_links": int(os.environ["IDEOGRAM_SCRATCH_LINKS"])} if os.environ.get("IDEOGRAM_SCRATCH_LINKS") else {}
    if os.environ.get("IDEOGRAM_SCRATCH_MAX_TOKENS"):
        # The most image tokens of the cases, 4096 at 1024x1024, or the value given.
        value = os.environ["IDEOGRAM_SCRATCH_MAX_TOKENS"]
        links["max_tokens"] = int(value) if value != "1" else max((w // 16) * (h // 16) for w, h in CASES)
    pipe = Ideogram4Pipeline.create_pipeline(
        mesh_device=mesh_device,
        height=1024,
        width=1024,
        run_warmup=bool(os.environ.get("IDEOGRAM_SCRATCH_WARMUP")),
        **links,
    )
    if os.environ.get("IDEOGRAM_SCRATCH_STUB_ENCODER"):
        # The text encoder hangs on a Wormhole 2x4 at the stack tip. It runs at a fixed length
        # whatever the image size, so for counting the programs per size it is replaced by random
        # features at the prompt's real token count.
        def encode(prompt: str, *, warm_readback: bool = False) -> tuple[torch.Tensor, int]:
            n_text = pipe.count_text_tokens(prompt)
            features = torch.randn(
                1, n_text, pipe.model_config.llm_features_dim, generator=torch.Generator().manual_seed(0)
            )
            return features.to(torch.bfloat16), n_text

        monkeypatch.setattr(pipe, "_encode", encode)

    if os.environ.get("IDEOGRAM_SCRATCH_STUB_VAE"):
        # The VAE decode hangs on a QuietBox 2 at 1024x1024, upstream main included. For counting
        # the transformer's programs per size, the decode keeps its latent work (denorm, readback,
        # unpatch) and returns gray instead of running the VAE.
        stage = pipe.decode_stage

        def decode(z: ttnn.Tensor, *, grid_h: int, grid_w: int) -> torch.Tensor:
            z = z * stage.latent_scale + stage.latent_shift
            z_torch = tensor.to_torch(z, mesh_axes=[None, None, None])
            z_nchw = pipeline_ideogram4.unpatchify_latent(z_torch, grid_h=grid_h, grid_w=grid_w, patch=stage.patch)
            b, _, h, w = z_nchw.shape
            return torch.zeros(b, 3, h * 8, w * 8)

        monkeypatch.setattr(stage, "decode", decode)

    if STEPS_PRESET == "ONE_STEP":
        # One step at guidance 7, to compare the paths before any drift.
        from models.tt_dit.pipelines.ideogram4 import sampler as sampler_module

        monkeypatch.setitem(
            sampler_module.PRESETS,
            "ONE_STEP",
            sampler_module.SamplerParameters(num_steps=1, guidance_schedule=(7.0,), mu=0.5, std=1.75),
        )

    if os.environ.get("IDEOGRAM_SCRATCH_DUMP_Z"):
        # Saves each request's final latent, [1, num_img, 128] on the host, to compare the paths.
        stage = pipe.decode_stage
        tag = os.environ.get("IDEOGRAM_SCRATCH_TAG", "")

        def dump(z: torch.Tensor, grid_h: int, grid_w: int) -> None:
            torch.save(z.float(), f"/tmp/ideogram-scratch-z-{grid_w * 16}x{grid_h * 16}{tag}.pt")

        if hasattr(stage, "decode_host"):
            decode_host = stage.decode_host

            def decode_host_dump(z: torch.Tensor, *, grid_h: int, grid_w: int) -> torch.Tensor:
                dump(z, grid_h, grid_w)
                return decode_host(z, grid_h=grid_h, grid_w=grid_w)

            monkeypatch.setattr(stage, "decode_host", decode_host_dump)
        decode_dev = stage.decode

        def decode_dump(z: ttnn.Tensor, *, grid_h: int, grid_w: int) -> torch.Tensor:
            dump(tensor.to_torch(z, mesh_axes=[None, None, None]), grid_h, grid_w)
            return decode_dev(z, grid_h=grid_h, grid_w=grid_w)

        monkeypatch.setattr(stage, "decode", decode_dump)

    # The pipeline runs on its own submesh, which has its own allocator and program cache.
    devices = [mesh_device, pipe.mesh_device]

    def entries() -> int:
        return sum(d.num_program_cache_entries() for d in devices)

    print(
        f"IDEO loaded in {time.perf_counter() - t0:.0f} s, entries {entries()}, "
        f"kernels {_kernels(kernel_root)}, DRAM/chip {_dram_mb(pipe.mesh_device):.0f} MB",
        flush=True,
    )
    if os.environ.get("IDEOGRAM_SCRATCH_CHECK_ENCODER"):
        _check_encoder(pipe, os.environ.get("IDEOGRAM_SCRATCH_PROMPT", PROMPT))
        return
    force = os.environ.get("IDEOGRAM_SCRATCH_FORCE")  # "record" or "follow"
    current = {}
    if force:
        # Both paths blend once per step. "record" saves each step's blended velocity; "follow"
        # saves its own and then steps with the recorded one, so its latent follows the recorded
        # trajectory and each step's velocity is computed from the same latent in both runs.
        blend = pipeline_ideogram4.cfg_blend

        def cfg_blend(v_cond, v_uncond, gw):
            v = blend(v_cond, v_uncond, gw)
            w, h, run = current["case"]
            num_img = (w // 16) * (h // 16)
            sharded = v.shape[1] != num_img
            mesh_axes = [None, pipe.sp_axis if sharded else None, None]
            parts = [tensor.to_torch(t, mesh_axes=mesh_axes)[:, :num_img].float() for t in (v, v_cond, v_uncond)]
            mine = parts[0]
            current["mine"].append(mine)
            current.setdefault("parts", []).append(parts[1:])
            if force == "record":
                return v
            given = current["given"][len(current["mine"]) - 1]
            full = torch.zeros(1, v.shape[1] * (pipe.sp_factor if sharded else 1), mine.shape[-1])
            full[:, :num_img] = given
            return tensor.from_torch(full, device=pipe.mesh_device, mesh_axes=mesh_axes)

        monkeypatch.setattr(pipeline_ideogram4, "cfg_blend", cfg_blend)

    for i, (w, h) in enumerate(CASES):
        for run in ("first", "repeat"):
            print(f"IDEO_STEP begin {w}x{h} {run}", file=sys.stderr, flush=True)
            e0, k0, d0 = entries(), _kernels(kernel_root), _dram_mb(pipe.mesh_device)
            t = time.perf_counter()
            current.update(case=(w, h, run), mine=[], parts=[])
            vfile = f"/tmp/ideogram-scratch-v-{w}x{h}"
            if force == "follow":
                current["given"] = torch.load(f"{vfile}-record.pt")
            latents = None
            if os.environ.get("IDEOGRAM_SCRATCH_PERTURB"):
                # The seed's noise plus 1% more, to see how far the steps amplify a small change.
                shape = (1, (w // 16) * (h // 16), 128)
                latents = torch.randn(shape, generator=torch.Generator().manual_seed(1234))
                latents += 0.01 * torch.randn(shape, generator=torch.Generator().manual_seed(99))
            img = pipe(
                prompts=[PROMPT], preset=STEPS_PRESET, seed=1234, traced=False, width=w, height=h, latents=latents
            )[0]
            ttnn.synchronize_device(pipe.mesh_device)
            dt = time.perf_counter() - t
            print(f"IDEO_STEP end {w}x{h} {run}", file=sys.stderr, flush=True)
            print(
                f"IDEO {w}x{h} {run}: {dt:.2f} s, {entries() - e0} entries, "
                f"{_kernels(kernel_root) - k0} kernels, DRAM/chip {d0:.0f} -> {_dram_mb(pipe.mesh_device):.0f} MB",
                flush=True,
            )
            if force and run == "first":
                torch.save(current["mine"], f"{vfile}-{force}.pt")
                torch.save(current.pop("parts"), f"{vfile}-{force}-parts.pt")
            if run == "first" and i < 2:
                img.save(f"/tmp/ideogram-scratch-{w}x{h}{os.environ.get('IDEOGRAM_SCRATCH_TAG', '')}.png")
