# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# KreaTextFusion (2 layerwise + projector + 2 refiner blocks) on a BH Galaxy (4, 8) mesh, fully
# replicated, against the krea-2 CPU reference `TextFusionTransformer` run in fp32 (weights cast
# from the bf16 checkpoint).
#
# Weights: `txtfusion.*` from $KREA2_WEIGHTS/turbo.safetensors when present, else random (printed).
# Input taps: Gaussian per tap with an RMS that grows with depth like a residual stream,
# geometric from 1 (tap 0, layer 2) to 32 (tap 11, layer 35), plus 4 fixed "massive activation"
# channels at 20x the tap RMS. The device gets the same bf16-rounded taps as the reference.
# Mask: the encoder's layout, [prompt..., pad..., suffix x5]; 300 valid of 512, and all 512 valid.
# Only valid rows are compared.

import os
import time
from pathlib import Path

import pytest
import torch

import ttnn

from ....models.transformers.krea2.text_fusion_krea2 import DIM, TAPS, TOKENS, KreaTextFusion
from ....reference.krea2.mmdit import TextFusionTransformer, _mask
from ....utils.tensor import from_torch
from ....utils.test import ring_params

BAR = (0.9999, 0.01)  # bf16 activations / weights
SUFFIX = 5  # "<|im_end|>\n<|im_start|>assistant\n" tokens kept after the padding
PREFIX = "txtfusion."


def _load_weights() -> tuple[dict[str, torch.Tensor], str]:
    path = Path(os.environ.get("KREA2_WEIGHTS", "/nonexistent")) / "turbo.safetensors"
    if path.exists():
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            keys = [k for k in f.keys() if k.startswith(PREFIX)]
            state = {k[len(PREFIX) :]: f.get_tensor(k) for k in keys}
        dtypes = sorted({str(t.dtype) for t in state.values()})
        return state, f"real ({len(state)} tensors, dtypes {dtypes})"

    ref = TextFusionTransformer(TAPS, DIM, 20, 4, False, 20)
    gen = torch.Generator().manual_seed(1)
    state = {}
    for k, v in ref.state_dict().items():
        if k.endswith("scale"):
            state[k] = 0.2 * torch.randn(v.shape, generator=gen)
        elif k == "projector.weight":
            state[k] = torch.empty(v.shape).uniform_(-(TAPS**-0.5), TAPS**-0.5, generator=gen)
        else:
            state[k] = torch.randn(v.shape, generator=gen) * v.shape[1] ** -0.5
        state[k] = state[k].bfloat16()
    return state, "random"


def _taps() -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, TOKENS, TAPS, DIM, generator=gen)
    rms = torch.logspace(0, 5, TAPS, base=2.0)  # 1 .. 32
    x = x * rms.reshape(1, 1, TAPS, 1)
    for c in (17, 1024, 1789, 2401):
        x[..., c] *= 20.0
    return x.bfloat16().float()


def _mask_for(valid: int) -> torch.Tensor:
    m = torch.zeros(1, TOKENS, dtype=torch.bool)
    if valid >= TOKENS:
        m[:] = True
    else:
        m[:, : valid - SUFFIX] = True
        m[:, TOKENS - SUFFIX :] = True
    return m


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    ref, out = ref.double().flatten(), out.double().flatten()
    pcc = torch.corrcoef(torch.stack([ref, out]))[0, 1].item()
    rmse_std = ((out - ref).pow(2).mean().sqrt() / ref.std()).item()
    return pcc, rmse_std


@pytest.mark.timeout(840)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params, id="bh_galaxy_4x8")],
    indirect=True,
)
def test_text_fusion(mesh_device: ttnn.MeshDevice) -> None:
    torch.manual_seed(0)
    t0 = time.perf_counter()
    state, source = _load_weights()
    print(f"weights: {source}, {time.perf_counter() - t0:.1f}s")

    ref = TextFusionTransformer(TAPS, DIM, 20, 4, False, 20)
    ref.load_state_dict({k: v.float() for k, v in state.items()})
    ref.eval()

    t0 = time.perf_counter()
    model = KreaTextFusion(mesh_device=mesh_device)
    model.load_torch_state_dict(state)
    print(f"device load: {time.perf_counter() - t0:.1f}s")

    x = _taps()
    print("tap rms: " + " ".join(f"{v:.2f}" for v in x.pow(2).mean(dim=(0, 1, 3)).sqrt().tolist()))

    layouts = {
        "taps4d": lambda: from_torch(x, device=mesh_device, mesh_axes=[None] * 4, dtype=ttnn.bfloat16),
        "dense": lambda: from_torch(
            x.reshape(1, TOKENS * TAPS, DIM), device=mesh_device, mesh_axes=[None] * 3, dtype=ttnn.bfloat16
        ),
    }

    results = []
    for valid in (300, 512):
        mask = _mask_for(valid)
        t0 = time.perf_counter()
        with torch.no_grad():
            expected = ref(x, mask=_mask(mask))[0][mask[0]]
        print(f"cpu reference valid={valid}: {time.perf_counter() - t0:.1f}s")

        for layout_name, put in layouts.items():
            if valid == 512 and layout_name == "taps4d":
                continue
            case = f"valid{valid}_{layout_name}"
            taps_tt = put()
            out = model(taps_tt, mask)
            ttnn.synchronize_device(mesh_device)
            start = time.perf_counter()
            out = model(taps_tt, mask)
            ttnn.synchronize_device(mesh_device)
            ms = (time.perf_counter() - start) * 1e3

            got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
            assert tuple(got.shape) == (1, TOKENS, DIM), got.shape
            # Every chip must hold the same output (replicated).
            last = ttnn.to_torch(ttnn.get_device_tensors(out)[-1]).float()
            same = torch.equal(got, last)

            pcc, rmse_std = _metrics(expected, got[0][mask[0]])
            ok = pcc >= BAR[0] and rmse_std <= BAR[1] and bool(torch.isfinite(got[0][mask[0]]).all()) and same
            print(
                f"METRIC case={case} pcc={pcc:.7f} rmse_std={rmse_std:.5f} bar_pcc={BAR[0]} "
                f"bar_rmse_std={BAR[1]} pass={ok}" + ("" if same else " replicas_differ=True")
            )
            print(f"TIMING case={case} ms={ms:.3f}")
            results.append((case, ok))

    failed = [c for c, ok in results if not ok]
    assert not failed, f"failed cases: {failed}"
