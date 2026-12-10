# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the matmul fidelities and all-gather matmul pins an H3 block and its attention pick.
Each is built with its sub-layers replaced by recorders, so only the module's own choices run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as am
from models.tt_dit.models.transformers.minimax_h3 import transformer_block_minimax_h3 as tb
from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm
from models.tt_dit.models.transformers.minimax_h3.agmm_config import AgmmMode
from models.tt_dit.models.vae.minimax_h3 import decoder_minimax_h3 as dm
from models.tt_dit.models.vae.minimax_h3 import vae_minimax_h3 as vm

SDPA_FLAG = "MINIMAX_H3_SDPA_MM_FIDELITY"
FF_UP_FLAG = "MINIMAX_H3_FF_UP_MM_FIDELITY"
QKV_FLAG = "MINIMAX_H3_QKV_MM_FIDELITY"
AGMM_MODE_FLAG = "MINIMAX_H3_AGMM_MODE"

LOFI, HIFI2, HIFI4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4
TINY = dict(hidden_size=8, num_heads=4, head_dim=2)
# The DiT's sizes, whose TP=4 layers are the pinned ones, and Blackhole's compute grid.
DIT = dict(hidden_size=5376, num_heads=56, head_dim=128)
DIT_FFN_DIM = 14336
BLACKHOLE = (12, 10)


def _stub(monkeypatch, module, *names, grid=(11, 10)):
    for name in names:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ttnn, "init_device_compute_kernel_config", lambda arch, **kwargs: ttnn.WormholeComputeKernelConfig(**kwargs)
    )
    axis = SimpleNamespace(mesh_axis=1, factor=4)
    return dict(
        mesh_device=SimpleNamespace(arch=lambda: None, compute_with_storage_grid_size=lambda: ttnn.CoreCoord(*grid)),
        ccl_manager=SimpleNamespace(topology=ttnn.Topology.Ring, num_links=2),
        parallel_config=SimpleNamespace(tensor_parallel=axis, sequence_parallel=axis),
    )


def _block(monkeypatch, *, adaln_curve: bool = False, grid=(11, 10), sizes=TINY, ffn_dim: int = 16, **kwargs):
    """A block for a pruned (`adaln_curve`) or a full checkpoint, and the kwargs it gave its attention and its
    feed-forward."""
    attn, ff = {}, {}
    mesh = _stub(monkeypatch, tb, "DistributedRMSNorm", "ColParallelLinear", grid=grid)
    monkeypatch.setattr(tb, "MiniMaxH3Attention", lambda **kwargs: attn.update(kwargs))
    monkeypatch.setattr(tb, "ParallelFeedForward", lambda *args, **kwargs: ff.update(kwargs))
    block = tb.MiniMaxH3TransformerBlock(
        **sizes, ffn_dim=ffn_dim, time_embed_dim=8, adaln_curve=adaln_curve, **mesh, **kwargs
    )
    return block, attn, ff


def _attention(monkeypatch, *, grid=(11, 10), sizes=TINY, **kwargs):
    mesh = _stub(monkeypatch, am, "ColParallelLinear", "DistributedRMSNorm", "bf16_tensor", grid=grid)
    monkeypatch.setattr(am, "is_blackhole", lambda: False)
    return am.MiniMaxH3Attention(**sizes, **mesh, **kwargs)


@pytest.mark.parametrize(("adaln_curve", "expected"), [(True, LOFI), (False, None)])
def test_ring_sdpa_default(monkeypatch, adaln_curve, expected):
    """Pruned (10Eros) checkpoints default the ring SDPA matmuls to LoFi; the others leave the op's HiFi2."""
    assert _block(monkeypatch, adaln_curve=adaln_curve)[1]["sdpa_matmul_fidelity"] == expected


def test_ring_sdpa_flag_beats_default(monkeypatch):
    """hifi2 in the flag is the way back from the block's LoFi default."""
    monkeypatch.delenv(SDPA_FLAG, raising=False)
    assert _attention(monkeypatch, sdpa_matmul_fidelity=LOFI).sdpa_matmul_fidelity == LOFI
    monkeypatch.setenv(SDPA_FLAG, "hifi2")
    assert _attention(monkeypatch, sdpa_matmul_fidelity=LOFI).sdpa_matmul_fidelity == HIFI2


@pytest.mark.parametrize(
    ("adaln_curve", "flag", "expected"),
    [
        (True, None, AgmmMode.BALANCED),
        (False, None, AgmmMode.ACCURATE),
        (True, "accurate", AgmmMode.ACCURATE),
        (False, "balanced", AgmmMode.BALANCED),
    ],
)
def test_block_agmm_mode_on_blackhole(monkeypatch, adaln_curve, flag, expected):
    """On Blackhole a pruned (10Eros) checkpoint defaults to the BALANCED pins, which are the bucketed path's:
    ff1 without fp32 Dst accumulation, and the same mode handed to the attention. MINIMAX_H3_AGMM_MODE beats the
    default; ACCURATE leaves the bucketed path on its table."""
    monkeypatch.delenv(AGMM_MODE_FLAG, raising=False)
    if flag:
        monkeypatch.setenv(AGMM_MODE_FLAG, flag)
    block, attn, ff = _block(monkeypatch, adaln_curve=adaln_curve, grid=BLACKHOLE, sizes=DIT, ffn_dim=DIT_FFN_DIM)
    balanced = expected == AgmmMode.BALANCED
    assert attn["agmm_mode"] == expected
    assert (block._ff1_pins is not None) == balanced
    ff1 = block._ff1_kwargs(SimpleNamespace(padded_shape=(1, 1, 9728, 1)))
    assert ff1["ff1_compute_kernel_config"].fp32_dest_acc_en != balanced
    assert ff["ff2_compute_kernel_config"].fp32_dest_acc_en


def test_bucketed_attention_pins(monkeypatch):
    """On the bucketed path the DiT attention runs the mode's to_qkv pin and keeps to_out on the table; the token
    refiner's attention (replicated sequence, no mode from its caller) keeps the table for both."""
    dit = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, agmm_mode=AgmmMode.BALANCED)
    assert not dit._qkv_pins["long"].compute_kernel_config.fp32_dest_acc_en
    assert dit._out_pins is None
    accurate = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, agmm_mode=AgmmMode.ACCURATE)
    assert accurate._qkv_pins is None and accurate._out_pins is None
    monkeypatch.setenv(AGMM_MODE_FLAG, "balanced")
    refiner = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, is_sequence_parallel=False)
    assert refiner._qkv_pins is None and refiner._out_pins is None


@pytest.mark.parametrize(
    ("adaln_curve", "value", "expected"),
    [(False, None, HIFI2), (False, "lofi", LOFI), (True, None, LOFI), (True, "hifi2", HIFI2)],
)
def test_ff_up_and_qkv_flags(monkeypatch, adaln_curve, value, expected):
    """On Blackhole a pruned (10Eros) checkpoint defaults the FF up and to_qkv matmuls to LoFi and a full one to
    HiFi2. The flags beat the default and move only these two matmuls, on a BALANCED pin too. The block reads both:
    an attention without a caller's fidelity (the token refiner's) keeps HiFi2."""
    for flag in (FF_UP_FLAG, QKV_FLAG):
        monkeypatch.delenv(flag, raising=False) if value is None else monkeypatch.setenv(flag, value)
    monkeypatch.setenv(AGMM_MODE_FLAG, "balanced")
    block, attn, ff = _block(monkeypatch, adaln_curve=adaln_curve, grid=BLACKHOLE, sizes=DIT, ffn_dim=DIT_FFN_DIM)
    assert ff["ff1_compute_kernel_config"].math_fidelity == attn["qkv_matmul_fidelity"] == expected
    assert ff["ff2_compute_kernel_config"].math_fidelity == block.mm_compute_kernel_config.math_fidelity == HIFI2
    assert _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT).qkv_compute_kernel_config.math_fidelity == HIFI2
    attention = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT, qkv_matmul_fidelity=expected)
    kwargs = attention._agmm_kwargs(
        attention._qkv_pins,
        5376,
        5376,
        SimpleNamespace(padded_shape=[1, 1, 9600, 5376]),
        attention.qkv_compute_kernel_config,
    )
    assert kwargs["compute_kernel_config"].math_fidelity == expected
    assert attention.mm_compute_kernel_config.math_fidelity == HIFI2


def test_a_pruned_checkpoint_without_its_speed_defaults_runs_like_a_full_one(monkeypatch):
    """`pruned_speed_defaults` False: ACCURATE pins and HiFi2 on the to_qkv, FF up and ring attention matmuls on
    Blackhole, and the flags still move each."""
    for flag in (AGMM_MODE_FLAG, FF_UP_FLAG, QKV_FLAG, SDPA_FLAG):
        monkeypatch.delenv(flag, raising=False)
    on_blackhole = dict(adaln_curve=True, grid=BLACKHOLE, sizes=DIT, ffn_dim=DIT_FFN_DIM)
    block, attn, ff = _block(monkeypatch, pruned_speed_defaults=False, **on_blackhole)
    assert attn["agmm_mode"] == AgmmMode.ACCURATE and block._ff1_pins is None
    assert attn["sdpa_matmul_fidelity"] is None
    assert ff["ff1_compute_kernel_config"].math_fidelity == attn["qkv_matmul_fidelity"] == HIFI2
    monkeypatch.setenv(AGMM_MODE_FLAG, "balanced")
    for flag in (FF_UP_FLAG, QKV_FLAG, SDPA_FLAG):
        monkeypatch.setenv(flag, "lofi")
    _, attn, ff = _block(monkeypatch, pruned_speed_defaults=False, **on_blackhole)
    assert attn["agmm_mode"] == AgmmMode.BALANCED
    assert ff["ff1_compute_kernel_config"].math_fidelity == attn["qkv_matmul_fidelity"] == LOFI
    # The attention reads the ring SDPA flag itself, over the None the block hands it.
    assert _attention(monkeypatch, sdpa_matmul_fidelity=attn["sdpa_matmul_fidelity"]).sdpa_matmul_fidelity == LOFI


def test_the_transformer_hands_pruned_speed_defaults_to_its_blocks(monkeypatch):
    block = {}
    mesh = _stub(monkeypatch, tm, "ColParallelLinear", "Linear", "MiniMaxH3TokenRefiner", "MiniMaxH3AdaLayerNormOut")
    monkeypatch.setattr(tm, "MiniMaxH3TransformerBlock", lambda **kwargs: block.update(kwargs))
    tm.MiniMaxH3Transformer3DModel(num_layers=1, adaln_curve=True, pruned_speed_defaults=False, **mesh)
    assert block["pruned_speed_defaults"] is False


def test_ff_up_and_qkv_default_off_blackhole(monkeypatch):
    """Off Blackhole a pruned checkpoint keeps both at HiFi2: LoFi was checked on Blackhole only."""
    for flag in (FF_UP_FLAG, QKV_FLAG):
        monkeypatch.delenv(flag, raising=False)
    _, attn, ff = _block(monkeypatch, adaln_curve=True)
    assert ff["ff1_compute_kernel_config"].math_fidelity == attn["qkv_matmul_fidelity"] == HIFI2


@pytest.mark.parametrize(
    ("fidelity", "projections", "sdpa"),
    [(None, [None] * 4, HIFI2), (LOFI, [LOFI] * 4, LOFI), (dm.ATTENTION_HIFI4, [HIFI4, HIFI4, None, None], HIFI4)],
)
def test_vae_decoder_matmul_fidelity(monkeypatch, fidelity, projections, sdpa):
    """The VAE hands its decoder the fidelity, and a decoder block gives it to its four projections and its SDPA;
    None gives the projections Linear's own config and the SDPA its HiFi2, and `ATTENTION_HIFI4` HiFi4 to the
    attention's two and its SDPA only, at the build and again after a fidelity was set."""
    made, own = {}, object()
    decoder = SimpleNamespace(register_eviction_hook=lambda hook: None)
    monkeypatch.setattr(dm, "MiniMaxH3ViTDecoder3d", lambda **kwargs: made.update(kwargs) or decoder)
    monkeypatch.setattr(vm.MiniMaxH3Vae, "_make_encoder", lambda self, **kwargs: None)
    vm.MiniMaxH3Vae(vm.MiniMaxH3VaeConfig(), task="t2va", mesh_device=None, decoder_matmul_fidelity=fidelity)
    assert made["matmul_fidelity"] == fidelity

    mesh = _stub(monkeypatch, dm, "RMSNorm", "bf16_tensor")["mesh_device"]
    monkeypatch.setattr(dm, "Linear", lambda *args, **kwargs: SimpleNamespace(compute_config=own))
    block = dm.MiniMaxH3TransformerBlock(8, num_heads=4, head_dim=2, mesh_device=mesh, matmul_fidelity=fidelity)

    def fidelities():
        configs = [linear.compute_config for linear in (block.attn.to_qkv, block.attn.to_out, block.ff1, block.ff2)]
        projections = [None if config is own else config.math_fidelity for config in configs]
        return projections, block.attn.sdpa_compute_kernel_config.math_fidelity

    assert fidelities() == (projections, sdpa)
    block.set_matmul_fidelity(HIFI4)
    assert fidelities() == ([HIFI4] * 4, HIFI4)
    block.set_matmul_fidelity(dm.ATTENTION_HIFI4)  # to_qkv, to_out and the SDPA at HiFi4, ff1 and ff2 at their own
    assert fidelities() == ([HIFI4, HIFI4, None, None], HIFI4)
    block.set_matmul_fidelity(None)
    assert fidelities() == ([None] * 4, HIFI2)


def _ring_config_kwargs(monkeypatch, attention):
    """The kwargs of a fresh ring joint SDPA config for 256 local tokens (None: the config was a cached one)."""
    made = []
    monkeypatch.setattr(ttnn, "SDPAProgramConfig", lambda **kwargs: made.append(kwargs) or SimpleNamespace(**kwargs))
    config = attention._sdpa_program_config(256, ring=True)
    return config, (made[0] if made else None)


def test_a_forward_can_run_the_ring_sdpa_matmuls_at_another_fidelity(monkeypatch):
    """`set_sdpa_matmul_fidelity` gives a program config of its own per fidelity; None goes back to the built one."""
    monkeypatch.delenv(SDPA_FLAG, raising=False)
    attention = _attention(monkeypatch, grid=BLACKHOLE, sizes=DIT)
    built, kwargs = _ring_config_kwargs(monkeypatch, attention)
    assert kwargs["matmul_math_fidelity"] is None
    attention.set_sdpa_matmul_fidelity(LOFI)
    lofi, kwargs = _ring_config_kwargs(monkeypatch, attention)
    assert kwargs["matmul_math_fidelity"] == LOFI and lofi is not built
    assert _ring_config_kwargs(monkeypatch, attention) == (lofi, None)
    attention.set_sdpa_matmul_fidelity(None)
    assert _ring_config_kwargs(monkeypatch, attention) == (built, None)


def _flash_fidelities(monkeypatch, flag, *, rung=73728, canvas=(48, 84), steps=6, warming=False, task="t2va"):
    """What the Flash pipeline sets before each forward of one request (`canvas` in latents, 16 pixels each)."""
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as flash

    if flag is None:
        monkeypatch.delenv(flash.SDPA_LOFI_FORWARDS_FLAG, raising=False)
    else:
        monkeypatch.setenv(flash.SDPA_LOFI_FORWARDS_FLAG, flag)
    monkeypatch.delenv(flash.TABLE_FLOOR_FLAG, raising=False)
    monkeypatch.setattr(flash, "is_blackhole", lambda: True)
    pipeline = object.__new__(flash.MiniMaxH3FlashPipeline)
    vars(pipeline).update(_warming=warming, task=task, tp_factor=4, sp_factor=8, bucket_denoise=True)
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16)
    calls = []
    transformer = SimpleNamespace(set_sdpa_matmul_fidelity=calls.append)
    pipeline._before_denoise(rung, canvas, steps)
    for step in range(steps):
        pipeline._before_step(transformer, step)
    return calls


@pytest.mark.parametrize(
    ("flag", "warming", "expected"),
    [
        ("1", False, [LOFI, None, None, None, None, None]),
        ("6", False, [None, None, None, None, None, LOFI]),
        ("6", True, [LOFI, None]),
        ("0", False, [None] * 6),
        ("0", True, [None, None]),
    ],
)
def test_flash_runs_the_listed_forwards_at_lofi(monkeypatch, flag, warming, expected):
    """The Flash pipeline sets the fidelity before each forward: LoFi on the listed ones (1-based), on any request.
    Warmup's first forward stands in for them, so both programs exist before a clip. "0" keeps every forward as built,
    on the measured cell too."""
    steps = 2 if warming else 6
    assert _flash_fidelities(monkeypatch, flag, steps=steps, warming=warming) == expected
    assert _flash_fidelities(monkeypatch, flag, rung=109568, steps=steps, warming=warming) == expected


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        ({}, [None, None, None, None, None, LOFI]),
        ({"steps": 2, "warming": True}, [LOFI, None]),
        ({"canvas": (42, 96)}, [None] * 6),  # 1536x672: as many pixels, another canvas
        ({"canvas": None}, [None] * 6),  # a low-res stage
        ({"rung": 76800}, [None] * 6),
        ({"rung": 109568}, [None] * 6),
        ({"steps": 8}, [None] * 8),
        ({"steps": 4}, [None] * 4),
        ({"task": "i2va"}, [None] * 6),
    ],
)
def test_flash_runs_the_last_forward_of_the_measured_text_cell_at_lofi(monkeypatch, request_, expected):
    """With the flag unset, the last forward of a 6-forward text request at rung 73728 on the 1344x768 canvas runs at
    LoFi, and warmup of that rung makes both programs. Every other request keeps each forward as built."""
    assert _flash_fidelities(monkeypatch, None, **request_) == expected


def test_flash_goes_back_to_the_built_fidelity_on_the_next_request(monkeypatch):
    """A request after one of the measured cell starts at the built value: each forward sets it."""
    assert _flash_fidelities(monkeypatch, None)[-1] is LOFI
    assert _flash_fidelities(monkeypatch, None, rung=109568)[0] is None
