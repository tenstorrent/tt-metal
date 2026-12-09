# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill stack's low-rank norm epsilon reaches the device (#68944): ttMLA's q_a / kv_a norm op (``ttnn.rms_norm``
with ``ttMLA.low_rank_norm_eps(config)``) on rows of several magnitudes, with the eps of each checkpoint's config
(Hy4-preview 1e-6, tencent/Hy4 1e-5), against fp32 on the host.

On rows of mean square 1e-6 the two eps give outputs 2.3x apart, so a device that ignored the value would fail here.
At the latents' own magnitudes the test records how many output values differ between the two eps, with an fp32
dest and with ttMLA's own compute kernel config (HiFi2, bf16 dest: the mean square + eps is then formed in bf16, where
1e-5 and 1e-6 are both below half a step of a mean square above about 5e-3; Hy4's layer-0 q_a / kv_a latents have
mean squares of 0.06 to 1.7 on the 4K golden's prompt). Board only (a mesh like the stack's). Lines start with
HY4_EPS.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.hy4_config import hy4_hf_config_from_json
from models.demos.deepseek_v3_d_p.tests.test_hy4_vl_config import _hy4, _preview_text
from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

SCALES = (1e-3, 1e-1, 0.3, 1.0, 10.0)  # row RMS


@pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)
@pytest.mark.parametrize("width", [512, 2048], ids=["kv_a", "q_a"])
def test_low_rank_norm_eps_on_device(mesh_device, width, monkeypatch):
    if is_mock():
        pytest.skip("board only")
    monkeypatch.delenv("HY4_LOW_RANK_NORM_EPS", raising=False)
    eps = {
        "hy4_preview": ttMLA.low_rank_norm_eps(hy4_hf_config_from_json(_preview_text())),
        "hy4": ttMLA.low_rank_norm_eps(hy4_hf_config_from_json(_hy4())),
    }
    assert eps == {"hy4_preview": 1e-6, "hy4": 1e-5}
    kernels = {
        "fp32 dest": ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
        ),
        # ttMLA.default_compute_kernel_config, what its q_a / kv_a norms run with
        "ttMLA's (bf16 dest)": ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        ),
    }
    torch.manual_seed(0)
    for (kname, kernel), scale in ((k, s) for k in kernels.items() for s in SCALES):
        x = (torch.randn(1, 1, 64, width) * scale).to(torch.bfloat16)
        tt_x = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        out = {}
        for name, e in eps.items():
            y = ttnn.rms_norm(tt_x, epsilon=e, compute_kernel_config=kernel, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out[name] = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).float()
            ttnn.deallocate(y)
        ttnn.deallocate(tt_x)
        xf = x.float()
        ms = xf.pow(2).mean(-1, keepdim=True)
        ref = {name: xf * torch.rsqrt(ms + e) for name, e in eps.items()}
        err = {name: float((out[name] - ref[name]).abs().max() / ref[name].abs().max()) for name in eps}
        differ = int((out["hy4"] != out["hy4_preview"]).sum())
        logger.info(
            f"HY4_EPS width {width} {kname} row rms {scale:g}: device vs fp32 max rel err {err}; values that differ between "
            f"eps 1e-5 and 1e-6: {differ} of {out['hy4'].numel()}"
        )
        for name in eps:
            assert err[name] < 3e-2, (kname, scale, name, err)
        if scale <= 1e-3:  # the eps dominates the mean square: the two must differ (about 2.3x)
            ratio = float((out["hy4_preview"].abs().mean() / out["hy4"].abs().mean()))
            assert 2.0 < ratio < 2.6, ratio
