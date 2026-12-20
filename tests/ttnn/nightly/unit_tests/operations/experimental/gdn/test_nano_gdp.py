import pytest
import torch
import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.gdn import gdn_decode_step_test_utils as u
from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = [run_for_blackhole(), pytest.mark.use_module_device]


def configure(householder_steps):
    u.DK = 128
    u.DV = 64
    u.NK = 6
    u.NV = 6
    u.HOUSEHOLDER_STEPS = householder_steps
    u.KD = u.NK * u.DK
    u.VD = u.NV * u.DV
    u.C = u.KD + householder_steps * (u.KD + u.VD)
    u.AZ = u.C + u.VD
    u.W = u.AZ + 32
    u.KV = (u.DK // 32) * (u.DV // 32)
    u.SCALE = u.DK**-0.5


def reference(hist, new_row, taps, dtb, nea, h, w, householder_steps):
    conv = hist[0] * taps[0] + hist[1] * taps[1] + hist[2] * taps[2] + new_row[: u.C] * taps[3]
    conv = torch.nn.functional.silu(conv)
    q = conv[: u.KD].reshape(u.NK, u.DK)
    k = conv[u.KD : (1 + householder_steps) * u.KD].reshape(householder_steps, u.NK, u.DK)
    v = conv[(1 + householder_steps) * u.KD : u.C].reshape(householder_steps, u.NV, u.DV)
    z = new_row[u.C : u.AZ]
    a = new_row[u.AZ : u.AZ + u.NV]
    b = new_row[u.AZ + u.NV : u.AZ + (1 + householder_steps) * u.NV].reshape(householder_steps, u.NV)
    beta = torch.sigmoid(b)
    g = nea * torch.nn.functional.softplus(a + dtb, beta=1.0, threshold=20.0)
    out = None
    for step in range(householder_steps):
        out, h = u.recurrence_reference(q, k[step], v[step], beta[step], g if step == 0 else torch.zeros_like(g), h, w)
    return out * torch.nn.functional.silu(z), h, [hist[0], hist[1], hist[2], new_row[: u.C]]


@pytest.mark.parametrize("householder_steps", [1, 3])
def test_nano_gdp_decode(device, householder_steps):
    configure(householder_steps)
    for fast_mode, fp32_state in ((True, False), (True, True)):
        inp = u.inputs(1, seed=1 + householder_steps)
        inp["w"] = (1.0 + 0.1 * torch.randn(u.NV, u.DV, generator=torch.Generator().manual_seed(50))).bfloat16()
        consts = u.consts_dev(device, inp)
        state = u.tile_dev(device, inp["h"].reshape(1, u.NV, u.DK, u.DV), ttnn.float32)
        hist = u.tile_dev(device, u.pack_rows(inp["rows"][0]).unsqueeze(0), ttnn.bfloat16)
        h_ref, rows_ref = inp["h"][0].clone(), [r.float() for r in inp["rows"][0]]
        taps = [t.float() for t in inp["tap_rows"]]
        gen = torch.Generator().manual_seed(10 + householder_steps)
        for step in range(6):
            row = u.token_rows(1, gen)[0]
            out_ref, h_ref, rows_ref = reference(
                rows_ref[1:],
                row.float(),
                taps,
                inp["dtb"].float(),
                inp["nea"].float(),
                h_ref,
                inp["w"].float(),
                householder_steps,
            )
            out = ttnn.to_torch(
                u.run(
                    u.tile_dev(device, row.reshape(1, 1, u.W), ttnn.bfloat16),
                    consts,
                    state,
                    hist,
                    fast_mode,
                    fp32_state,
                    ttnn.float32,
                    householder_steps=householder_steps,
                )
            ).reshape(-1)
            h_t = ttnn.to_torch(state).reshape(1, u.NV, u.DK, u.DV)
            u.assert_close_to_reference(
                f"R={householder_steps} step {step}", fast_mode, fp32_state, out_ref[None], out[None], h_ref[None], h_t
            )
            assert torch.equal(
                ttnn.to_torch(hist)[0], u.pack_rows([r.bfloat16() for r in rows_ref])
            ), f"step {step}: history"
