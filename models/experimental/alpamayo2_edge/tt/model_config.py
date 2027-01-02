# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision and program-config helpers shared by the TTNN vision tower, language model and action expert.

Activations are bf16, except the expert's flow actions, which stay fp32 (``tt/expert/model_config.py``), and the
vision linears' outputs, which are ``Precision.vision_activations``. Norm weights, biases and the embedding and
rotary tables are bf16. Norms, SDPA and the rotary embedding run at HiFi2; norms accumulate in fp32, SDPA in bf16.
Matmul weights, fidelity and accumulation are each block's ``Precision``.
"""

import math
import os
from dataclasses import dataclass, replace

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b


def matmul_compute_config(device, math_fidelity=ttnn.MathFidelity.HiFi2, fp32_accumulation=True):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_accumulation,
        packer_l1_acc=True,
    )


@dataclass(frozen=True)
class MatmulPrecision:
    """A block's matmul math fidelity and accumulation."""

    fidelity: ttnn.MathFidelity
    fp32_accumulation: bool

    def compute_config(self, device):
        return matmul_compute_config(device, self.fidelity, self.fp32_accumulation)


@dataclass(frozen=True)
class Precision:
    """The precision of each block, passed to every module at construction.

    Dtypes: the vision linears' outputs, the decode copies of the decoder layers' matmul weights, the vocabulary
    head's weights, the KV cache, which the action expert reads and writes too, and the expert decoder's matmul
    weights. Matmul fidelity and accumulation: the vision tower's, the text prefill's, the decode step's and the
    expert decoder's. Everything else keeps bf8 weights at HiFi2 with fp32 accumulation: the prefill's and the
    vision tower's weights, the vocabulary head's matmul, the last-token selector and the expert's action
    projections.

    The text prefill's and the expert's fidelity also sets their attention's. A block's accumulation also sets its
    rotary's and the vision tower's LayerNorms'; the text prefill's and decode step's sets whether their attention
    takes the approximate exponential (at bf16 accumulation), the prefill's picks the dtype of fc1's and the
    output projection's outputs (``prefill_output_dtype``) and the decode step's that of fc1's output
    (``decode_fc1_output_dtype``). The decode step's matmuls themselves accumulate in fp32 at either setting
    (``decode_linear_compute_config``).

    bf16 accumulation doubles the output tiles the destination register holds and, with bf8 activations, halves
    the matmuls' buffers, so each block's model_config picks larger blocks for it.
    """

    vision_activations: ttnn.DataType
    vision: MatmulPrecision
    prefill: MatmulPrecision
    decode_weights: ttnn.DataType
    decode: MatmulPrecision
    lm_head_weights: ttnn.DataType
    kv_cache: ttnn.DataType
    expert_weights: ttnn.DataType
    expert: MatmulPrecision


LOW_MATMUL = MatmulPrecision(ttnn.MathFidelity.LoFi, fp32_accumulation=False)
FULL_MATMUL = MatmulPrecision(ttnn.MathFidelity.HiFi2, fp32_accumulation=True)
# The default.
LOW_PRECISION = Precision(
    vision_activations=ttnn.bfloat8_b,
    vision=LOW_MATMUL,
    prefill=LOW_MATMUL,
    decode_weights=ttnn.bfloat4_b,
    decode=LOW_MATMUL,
    lm_head_weights=ttnn.bfloat4_b,
    kv_cache=ttnn.bfloat8_b,
    expert_weights=ttnn.bfloat4_b,
    expert=LOW_MATMUL,
)
# The highest precision every knob reaches, and the one the tests' standard gates hold.
FULL_PRECISION = Precision(
    vision_activations=ttnn.bfloat16,
    vision=FULL_MATMUL,
    prefill=FULL_MATMUL,
    decode_weights=ttnn.bfloat8_b,
    decode=FULL_MATMUL,
    lm_head_weights=ttnn.bfloat8_b,
    kv_cache=ttnn.bfloat16,
    expert_weights=ttnn.bfloat8_b,
    expert=FULL_MATMUL,
)

_PRESETS = {"low": LOW_PRECISION, "full": FULL_PRECISION}
_ACTIVATION_DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}
_WEIGHT_DTYPES = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
_FIDELITIES = {"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}
_ACCUMULATIONS = {"fp32": True, "bf16": False}
# Each ALPAMAYO_PRECISION knob: the Precision field it sets (a block's MatmulPrecision field after a dot) and the
# values it takes, highest precision first.
_KNOBS = {
    "vision_act": ("vision_activations", _ACTIVATION_DTYPES),
    "vision_fid": ("vision.fidelity", _FIDELITIES),
    "vision_acc": ("vision.fp32_accumulation", _ACCUMULATIONS),
    "prefill_fid": ("prefill.fidelity", _FIDELITIES),
    "prefill_acc": ("prefill.fp32_accumulation", _ACCUMULATIONS),
    "decode_w": ("decode_weights", _WEIGHT_DTYPES),
    "decode_fid": ("decode.fidelity", _FIDELITIES),
    "decode_acc": ("decode.fp32_accumulation", _ACCUMULATIONS),
    "lm_head_w": ("lm_head_weights", _WEIGHT_DTYPES),
    "kv": ("kv_cache", _ACTIVATION_DTYPES),
    "expert_w": ("expert_weights", _WEIGHT_DTYPES),
    "expert_fid": ("expert.fidelity", _FIDELITIES),
    "expert_acc": ("expert.fp32_accumulation", _ACCUMULATIONS),
}


def _set(precision: Precision, path: str, value) -> Precision:
    field, _, sub = path.partition(".")
    return replace(precision, **{field: replace(getattr(precision, field), **{sub: value}) if sub else value})


def parse_precision(text: str) -> Precision:
    """``[low|full][,knob=value...]``: a preset, ``low`` when left out, then single knobs over it, for example
    ``full,decode_w=bf4`` or ``kv=bf16``."""
    items = [item.strip() for item in text.split(",") if item.strip()]
    precision = LOW_PRECISION
    if items and items[0] in _PRESETS:
        precision = _PRESETS[items.pop(0)]
    seen = set()
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or key not in _KNOBS:
            raise ValueError(
                f"ALPAMAYO_PRECISION: {item!r} is not knob=value; presets {', '.join(_PRESETS)} come first, "
                f"knobs are {', '.join(_KNOBS)}"
            )
        if key in seen:
            raise ValueError(f"ALPAMAYO_PRECISION sets {key} twice")
        seen.add(key)
        path, values = _KNOBS[key]
        if value not in values:
            raise ValueError(f"ALPAMAYO_PRECISION: {key} takes one of {', '.join(values)}, not {value!r}")
        precision = _set(precision, path, values[value])
    return precision


def precision_from_env() -> Precision:
    """``ALPAMAYO_PRECISION`` as ``parse_precision`` reads it."""
    return parse_precision(os.environ.get("ALPAMAYO_PRECISION", ""))


# Output tiles the destination register holds with fp32 accumulation, the bound ``largest_subblock`` picks
# subblocks under. bf16 accumulation doubles it; the configs measured for it set wider subblocks explicitly.
DEST_TILES = 4
# The decoder MLPs' ``relu(x) ** 2``; prefill fuses the relu into fc1 and squares after it.
RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
RELU_SQUARE = [RELU, ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
# Device memory for the prefill's, the decode step's and the flow's recorded commands: headroom, not a
# measured size.
TRACE_REGION_SIZE = 512 << 20


def round_up_to_tile(n: int) -> int:
    return math.ceil(n / TILE) * TILE


def largest_divisor(n: int, limit: int) -> int:
    return max(d for d in range(1, limit + 1) if n % d == 0)


def sdpa_program_config(
    device, q_chunk: int, k_chunk: int, exp_approx: bool = False, max_cores_per_head_batch: int = 16
) -> ttnn.SDPAProgramConfig:
    """On the whole grid; zero chunk sizes let the decode op pick them for the cache length.
    ``max_cores_per_head_batch`` bounds the decode op's cores that split one KV head's cache rows; 16 is the op's
    default."""
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=exp_approx,
        max_cores_per_head_batch=max_cores_per_head_batch,
    )


def sharded_norm_program_config(grid: tuple[int, int], block_h: int, block_w: int):
    """A norm over block shards of ``block_h`` x ``block_w`` tiles on ``grid`` (x, y), writing the same shards."""
    return ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid,
        subblock_w=largest_divisor(block_w, DEST_TILES),
        block_h=block_h,
        block_w=block_w,
        inplace=False,
    )


def norm_compute_config(device, fp32_accumulation: bool = True):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_accumulation,
        packer_l1_acc=False,
    )


def sdpa_compute_config(device, math_fidelity=ttnn.MathFidelity.HiFi2):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
