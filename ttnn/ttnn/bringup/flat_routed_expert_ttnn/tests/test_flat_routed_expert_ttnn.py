# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.flat_routed_expert against its torch semantics (reference.py), one random-input case per captured model
call (cases.py). The op's plan, weight layout and done words come from the fork's
FlatRoutedExpert (flat_expert.py) with the case's literal configuration; the weights are random values the case's
block-float dtype holds exactly (check_exact), so the reference multiplies the same weights as the device.

flat_routed_expert (the shared expert's call): every chip's y rows (flat row i = its expert's token_index[i]) vs the
float64 FFN of those rows. (flat_routed_expert_with_program's weighted-combine cases went with ttnn.bringup.combine_rf
in deepseek_v41_flash_d_p CL.1, 2026-12-02: no model calls it with a program any more.)

Limits (F139): rel L2 per chip within calib x the reference at the op's real formats vs float64
(fork_cases.noise_limit; reference.ffn(formats=): bfp8 x / h tiles, the FPU's operand bits at the call's fidelity,
fp32 sums, bf16 y). PCC printed (a diagnostic).
Determinism: 5 runs on A with one on B between, bit-identical (section 4b of the skill).

The fork's own unit suite is tests/unit/; tests/test_flat_bench.py is its perf bench."""

import importlib.util
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.bringup.testing import determinism
from ttnn.bringup.flat_routed_expert_ttnn import flat_layouts
from models.demos.common.bringup.testing.fork_cases import CALIB, noise_limit, round_to

_HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"bringup_flat_routed_expert_ttnn_tests_{name}", _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = _load("reference")
CASES = _load("cases").CASES
_MANT = {"bf8": 7, "bf4": 3}

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="the flat routed expert is Blackhole-only")


def _device_params(c):
    p = dict(c["device_params"])
    p["fabric_config"] = getattr(ttnn.FabricConfig, p["fabric_config"])
    if "fabric_payload_bytes" in p:  # the model's fabric packet payload (harness.device_params)
        rc = ttnn._ttnn.fabric.FabricRouterConfig()
        rc.max_packet_payload_size_bytes = int(p.pop("fabric_payload_bytes"))
        p["fabric_router_config"] = rc
    p["require_exact_physical_num_devices"] = True
    return p


def _expert(c, g):
    """One expert's (W1 [I, H], W3 [I, H], W2 [H, I]) as stored [N, K]: N(0, w_std) rounded to values the case's
    block-float dtype holds exactly (16-value groups along K, the groups the op packs with weights_nk)."""
    H, I, m = c["H"], c["I"], _MANT[c["wdtype"]]
    w = lambda *shape: ref.block_round(  # noqa: E731
        torch.randn(*shape, generator=g) * c["w_std"], m, ties="even", clamp=True
    )
    return w(I, H), w(I, H), w(H, I)


def _rm(mesh_device, t, mapper, dtype):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def _layout(c):
    """The case's layout: a flat_layouts preset name, or a dict of FlatLayoutOptions fields."""
    lay = c["layout"]
    return getattr(flat_layouts, lay) if isinstance(lay, str) else dict(lay)


def _formats(c):
    return dict(x_bf16=c["x_bf16"], h_bf16=c["h_bf16"], fidelity=ref.FIDELITY[c["math_fidelity"]])


def _rel_pcc(got, want):
    rel = float((got - want).norm() / want.norm())
    a, b = (got - got.mean()).flatten(), (want - want.mean()).flatten()
    return rel, float(a @ b / (a.norm() * b.norm()))


_SHARED = [c for c in CASES if c["op"] == "flat_routed_expert"]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "mesh_device, device_params, case",
    [(tuple(c["mesh"]), _device_params(c), c) for c in _SHARED],
    ids=[c["id"] for c in _SHARED],
    indirect=["mesh_device", "device_params"],
)
def test_flat_routed_expert(mesh_device, device_params, case):
    from ttnn.bringup.flat_routed_expert_ttnn.flat_expert import FlatRoutedExpert

    c = case
    R, C = c["mesh"]
    H, S = c["H"], c["S"]
    assert c["epc"] == 1 and c["n_global"] == 1, "the case's one always-on expert"
    g = torch.Generator().manual_seed(c["seed"])
    cols = [_expert(c, g) for _ in range(C)]  # mesh column cc's slice of the shared expert (device r C + cc)
    fe = FlatRoutedExpert(
        mesh_device,
        [[cols[d % C]] for d in range(R * C)],
        m=c["m"],
        H=H,
        I=c["I"],
        gids=[[0] for _ in range(R * C)],
        n_global=1,
        wdtype=c["wdtype"],
        act=c["act"],
        pin=c["pin"],
        x_bf16=c["x_bf16"],
        h_bf16=c["h_bf16"],
        weights_nk=c["weights_nk"],
        check_exact=True,
        layout=_layout(c),
    )
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    chips = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=(0, 1))
    counts = _rm(mesh_device, torch.tensor([[S]], dtype=torch.int32), rep, ttnn.uint32)
    regions = _rm(mesh_device, torch.tensor([[0]], dtype=torch.int32), rep, ttnn.uint32)
    # chip (r, cc) reads its mesh row's S rows of the column's gathered [R S, H] rows: token index r S + t
    tok = torch.stack([r * S + torch.arange(S) for r in range(R)]).to(torch.int32)
    tidx = ttnn.reshape(_rm(mesh_device, tok.reshape(R, 1, 1, S).expand(R, C, 1, S), chips, ttnn.uint32), [1, S])

    def inputs(seed):
        gx = torch.Generator().manual_seed(seed)
        x = torch.randn(C, R * S, H, generator=gx).to(torch.bfloat16)  # mesh column cc's gathered rows
        xd = _rm(mesh_device, x.unsqueeze(0).expand(R, C, R * S, H), chips, ttnn.bfloat16)
        return x, ttnn.reshape(xd, [R * S, H])  # (the model's [R S, H] per chip)

    def call(xd):
        return fe(
            xd,
            counts,
            regions,
            token_index=tidx,
            y_bf16=c["y_bf16"],
            down_fp32=c["down_fp32"],
            math_fidelity=c["math_fidelity"],
            pack_stochastic_rounding=False,
        )

    x, xd = inputs(c["seed"] + 100)
    out = call(xd)
    assert out.dtype == ttnn.bfloat16 and list(out.shape)[-1] == H, (out.dtype, out.shape)
    fmt = _formats(c)
    for d, t in enumerate(ttnn.get_device_tensors(out)):
        r, cc = divmod(d, C)
        got = ttnn.to_torch(t).double().reshape(-1, H)[:S]
        xs = x[cc, r * S : (r + 1) * S]
        w = cols[cc]

        def fn(xx):
            return ref.ffn(xx, *(t_.to(xx.dtype) for t_ in w), c["act"], formats=fmt)

        want = fn(xs.double())
        lim = noise_limit(fn, [xs], c["noise"]["inputs"], c["noise"]["out"])
        rel, pcc = _rel_pcc(got, want)
        logger.info(
            f"{c['id']} chip {d}: rel {rel:.3e} (limit {lim['rel']:.3e}, noise {lim['noise_rel']:.3e}) "
            f"pcc {pcc:.6f} (a diagnostic)"
        )
        assert rel <= lim["rel"], f"chip {d}: rel L2 {rel:.3e} > limit {lim['rel']:.3e}"
    _, xd_b = inputs(c["seed"] + 101)
    determinism.assert_deterministic(lambda: call(xd), lambda: call(xd_b), first=out, label=c["id"])
