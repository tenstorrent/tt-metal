# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Shared base classes and validation for fuser config schemas.

Each architecture (wormhole/parser.py, blackhole/parser.py, quasar/parser.py) inherits from the base
classes defined here and supplies plain dicts that control all validation and
construction. The dicts are:

    FPU_MAP              op name to (factory(schema), checks), set via _fpu_map class attr
    UNPACKER_MAP         unpacker name to (factory(schema), checks), set via _unpacker_map class attr
    PACKER_MAP           packer name to (class, checks), set via _packer_map class attr
    OUTPUT_DIMS          op name to lambda(in0, in1), set via _output_dims class attr
    UNARY/BINARY/
    TERNARY_SFPU_OPS     set of supported MathOperation, set via _sfpu_ops class attr
    _checks             SFPU predicates over (schema, tile_shape, dest_acc)
    _plan_checks        predicates over (schema, resolved_call, written_dest_tiles)
"""

from textwrap import indent
from typing import Annotated, ClassVar, Dict, List, Literal, Optional, Tuple, Union

from fuser.format_inference import infer_operation_formats, validate_pipeline_formats
from fuser.fpu_node import FpuNode
from fuser.l1_operation import L1Operation
from fuser.pack_node import PackNode
from fuser.pipeline_plan import dest_tile_capacity, plan_pipeline
from fuser.sfpu_node import SfpuNode
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat
from helpers.llk_params import (
    AccToDest,
    ApproximationMode,
    BroadcastType,
    DestSync,
    EltwiseBinaryReuseDestType,
    L1Accumulation,
    MathFidelity,
    MathOperation,
    PackerReluType,
    ReduceDimension,
    ReducePool,
    Transpose,
    UnpackToDest,
)
from helpers.tile_constants import DEFAULT_TILE_C_DIM, DEFAULT_TILE_R_DIM
from helpers.tile_shape import (
    TileShape,
    construct_tile_shape,
    reduce_dense_output_tile_dims,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

SUPPORTED_TILE_SIZES = {
    (1, 32),
    (2, 32),
    (4, 32),
    (8, 32),
    (16, 32),
    (32, 32),
    (16, 16),
    (32, 16),
}

SFPU_TILE_SIZES = {
    (16, 32),
    (32, 16),
    (32, 32),
}

INDEX_SLOT_NAMES = ("in0", "in1", "dest", "out", "src0", "src1", "src2")

TOPK_DEST_TILES = 4
TOPK_BLOCK_SIZE = [DEFAULT_TILE_R_DIM, TOPK_DEST_TILES * DEFAULT_TILE_C_DIM]
TOPK_MAX_M_ITER = 9


class IndexSlotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base: int = 0
    multipliers: Dict[str, int] = {}


class IndexSequence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int = 0
    count: int = Field(gt=0)
    step: int = 1

    def expand(self) -> List[int]:
        return [self.start + index * self.step for index in range(self.count)]


IndexSlot = Union[List[int], int, IndexSlotSpec, IndexSequence]


class IndexesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: Optional[str] = None
    in0: Optional[IndexSlot] = None
    in1: Optional[IndexSlot] = None
    dest: Optional[IndexSlot] = None
    out: Optional[IndexSlot] = None
    src0: Optional[IndexSlot] = None
    src1: Optional[IndexSlot] = None
    src2: Optional[IndexSlot] = None

    @field_validator(*INDEX_SLOT_NAMES, mode="after")
    @classmethod
    def expand_sequence(cls, value):
        if isinstance(value, list) and not value:
            raise ValueError("index lists must not be empty")
        return value.expand() if isinstance(value, IndexSequence) else value

    @model_validator(mode="after")
    def validate_lists(self) -> "IndexesSchema":
        template = {
            s: len(getattr(self, s))
            for s in ("dest", "src0", "src1", "src2")
            if isinstance(getattr(self, s), list)
        }
        walked = {
            s: len(getattr(self, s))
            for s in ("in0", "in1", "out")
            if isinstance(getattr(self, s), list)
        }
        if len(set(template.values())) > 1:
            raise ValueError(
                f"dest/src block lists must have the same length, got {template}"
            )
        if len(set(walked.values())) > 1:
            raise ValueError(
                f"in0/in1/out block lists must have the same length, got {walked}"
            )
        return self

    def slot_overrides(self) -> Dict[str, IndexSlot]:
        return {
            slot: getattr(self, slot)
            for slot in INDEX_SLOT_NAMES
            if getattr(self, slot) is not None
        }


def reject(condition, message):
    return (condition, message)


def validate_checks(checks, *args):
    for check, message in checks:
        if check(*args):
            raise ValueError(message(*args) if callable(message) else message)


DENSE_TILES_CHECKS = [
    reject(
        lambda s, a, b: s.dense_tiles
        and get_chip_architecture() != ChipArchitecture.QUASAR,
        "dense_tiles is supported only on Quasar",
    ),
    reject(
        lambda s, a, b: s.dense_tiles and s.operation != "Reduce",
        "dense_tiles is supported only for Reduce",
    ),
]


def format_tile_dims(shapes) -> str:
    return ", ".join(str(tuple(shape)) for shape in shapes)


def require_src_a_tiles(*shapes):
    return reject(
        lambda s, a, b: a is not None and a.tile_shape.tile_dims not in shapes,
        f"Only {format_tile_dims(shapes)} tiles are supported for this operation",
    )


def require_src_b_tiles(*shapes):
    return reject(
        lambda s, a, b: b is not None and b.tile_shape.tile_dims not in shapes,
        f"Only {format_tile_dims(shapes)} in1 tiles are supported for this operation",
    )


def require_dest_tiles(*shapes):
    return reject(
        lambda s, a, b: s._dest_tile_shape is None
        or s._dest_tile_shape.tile_dims not in shapes,
        f"Only {format_tile_dims(shapes)} dest tiles are supported for this operation",
    )


def forced_unpackers(*names, when=None, note=None):
    def condition(s, a, b):
        if when is not None and not when(s, a, b):
            return False
        return s.unpacker is not None and s.unpacker not in names

    allowed = names[0] if len(names) == 1 else f"one of: {', '.join(names)}"
    return reject(condition, f"unpacker must be {allowed}{f' {note}' if note else ''}")


reuses_dest = lambda s, a, b: s.reuse_dest != EltwiseBinaryReuseDestType.NONE

eltwise_unpacker_rules = [
    forced_unpackers("UnpackerA", when=reuses_dest, note="when reuse_dest is set"),
    forced_unpackers(
        "UnpackerAB",
        when=lambda s, a, b: not reuses_dest(s, a, b),
        note="unless reuse_dest is set",
    ),
]

NO_BROADCAST = reject(
    lambda s, a, b: s.broadcast_type != BroadcastType.None_,
    "broadcast is not supported for this kernel",
)

NO_TRANSPOSE = reject(
    lambda s, a, b: s.has_transpose,
    "transpose is not supported for this kernel",
)

NO_TRANSPOSE_FACES = reject(
    lambda s, a, b: s.transpose_faces == Transpose.Yes,
    "transpose_faces is not supported, only transpose_within_face",
)

NO_UNPACK_TO_DEST = reject(
    lambda s, a, b: s.unpack_to_dest == UnpackToDest.Yes,
    "unpack_to_dest is not supported for this kernel",
)

NO_TRANSPOSE_UNPACK_TO_DEST = reject(
    lambda s, a, b: s.unpack_to_dest == UnpackToDest.Yes and s.has_transpose,
    "does not support transpose with unpack_to_dest",
)

NO_BROADCAST_REUSE_DEST = reject(
    lambda s, a, b: s.broadcast_type != BroadcastType.None_
    and s.reuse_dest != EltwiseBinaryReuseDestType.NONE,
    "broadcast does not support reuse_dest",
)

NO_BROADCAST_ACC_TO_DEST = reject(
    lambda s, a, b: s.broadcast_type != BroadcastType.None_
    and s.acc_to_dest == AccToDest.Yes,
    "broadcast does not support acc_to_dest",
)

IN0_REQUIRED = reject(
    lambda s, a, b: a is None,
    "in0 is required: this operation reads an operand from L1",
)

IN1_REQUIRED = reject(
    lambda s, a, b: b is None,
    "in1 is required: this operation reads a second operand",
)

NO_REUSE_DEST = reject(
    reuses_dest, "reuse_dest is only supported for Eltwise operations"
)

DEST_TO_SRCA_NEEDS_ACC = reject(
    lambda s, a, b: s.reuse_dest == EltwiseBinaryReuseDestType.DEST_TO_SRCA
    and s.acc_to_dest != AccToDest.Yes,
    "reuse_dest DEST_TO_SRCA requires acc_to_dest: true",
)

LOFI_ONLY = reject(
    lambda s, a, b: s.math_fidelity != MathFidelity.LoFi,
    "only LoFi math fidelity is supported for this operation",
)

REDUCE_PARAMS_REQUIRED = reject(
    lambda s, a, b: s.reduce_pool is None or s.reduce_dim is None,
    "Reduce requires both reduce_pool and reduce_dim",
)

MATMUL_OPERAND_DIMS = reject(
    lambda s, a, b: a is not None
    and b is not None
    and a.dimensions[1] != b.dimensions[0],
    "Matmul: incompatible dimensions for in0 and in1",
)

MATMUL_INNER_TILE_DIMS = reject(
    lambda s, a, b: a is not None
    and b is not None
    and (
        a.tile_shape.total_col_dim() != b.tile_shape.total_row_dim()
        or a.tile_shape.tile_dims == (16, 16)
        or b.tile_shape.tile_dims not in ((32, 32), (32, 16), (16, 32))
    ),
    "Matmul tile inner dimensions must match: in0 cols must equal in1 rows; "
    "in0 tile shape (16, 16) is not supported; "
    "in1 tile shape must be (32, 32), (32, 16), or (16, 32)",
)

TRANSPOSE_NEEDS_FULL_TILE = reject(
    lambda s, a, b: a is not None
    and s.has_transpose
    and a.tile_shape.tile_dims != (32, 32),
    "Only (32, 32) tiles are supported with transpose",
)

TRANSPOSE_WITHIN_FACE_REQUIRED = reject(
    lambda s, a, b: s.transpose_within_face != Transpose.Yes,
    "TransposeDest requires transpose_within_face = Yes",
)

SCALAR_BCAST_NO_TRANSPOSE_FACES = reject(
    lambda s, a, b: s.broadcast_type == BroadcastType.Scalar
    and s.transpose_faces == Transpose.Yes,
    "SrcA transpose is not supported with scalar broadcast",
)

NO_COL_ROW_BCAST_32X16 = reject(
    lambda s, a, b: a is not None
    and s.broadcast_type in (BroadcastType.Column, BroadcastType.Row)
    and a.tile_shape.tile_dims == (32, 16),
    "32x16 tiles are not supported for eltwise with column/row broadcast",
)

DATACOPY_TILE_32X32_ONLY = reject(
    lambda s, a, b: a is not None
    and a.tile_shape.tile_dims != (32, 32)
    and (
        s.has_transpose
        or s.broadcast_type in (BroadcastType.Column, BroadcastType.Row)
        or (
            s.unpack_to_dest == UnpackToDest.Yes
            and s.broadcast_type != BroadcastType.None_
        )
    ),
    "Only (32, 32) tiles are supported for Datacopy with transpose, col/row broadcast, or unpack-to-dest with broadcast",
)

SUB_BCAST_COL_REQUIRED = reject(
    lambda s, a, b: s.broadcast_type != BroadcastType.Column,
    'SubBcastColCustom requires broadcast_type: "COL"',
)

L1_ACC_FORMAT_SUPPORTED = reject(
    lambda s, output: s.pack_l1_accumulation == L1Accumulation.Yes
    and not output.data_format.supports_l1_accumulation(),
    "Output data format does not support L1 accumulation",
)

PACK_FULL_TILE_ONLY = reject(
    lambda s, output: output.tile_shape.total_num_faces() != 4,
    "PackUntilize supports only 32x32 output tiles",
)

PACK_NO_BLOCK_FLOAT = reject(
    lambda s, output: output.data_format.is_block_float(),
    "PackUntilize does not support block float output formats",
)

PACK_NO_L1_ACC = reject(
    lambda s, output: s.pack_l1_accumulation == L1Accumulation.Yes,
    "PackUntilize does not support L1 accumulation",
)


def needs_integer_typecast(source: DataFormat, output: DataFormat) -> bool:
    if not source.is_integer() or source == output:
        return False
    return source.is_32_bit() or DataFormat.UInt16 in (source, output)


def is_tiny_tile_bfp8(operand):
    return (
        operand is not None
        and operand.data_format == DataFormat.Bfp8_b
        and operand.tile_shape.face_r_dim < 16
    )


INT_FPU_REQUIRES_DEST_ACC = reject(
    lambda node, config: not config.dest_acc.value
    and any(
        fmt.needs_int8_math_config() for fmt in (node.unpack_A_dst, node.unpack_B_dst)
    ),
    "Int8/UInt8/Int32 FPU math requires dest_acc: true",
)

NO_UINT16_DEST_ACC = reject(
    lambda node, config: config.dest_acc.value
    and DataFormat.UInt16 in (node.unpack_A_dst, node.unpack_B_dst),
    "UInt16 FPU math requires dest_acc: false",
)

NO_TINY_TILE_BFP8_INPUT = reject(
    lambda node, config: is_tiny_tile_bfp8(node.src_a) or is_tiny_tile_bfp8(node.src_b),
    "Bfp8_b does not support tiny tiles",
)

INTEGER_PACK_NEEDS_TYPECAST = reject(
    lambda output, source: isinstance(source, FpuNode)
    and source.src_a is not None
    and needs_integer_typecast(source.src_a.data_format, output.data_format),
    lambda output, source: f"{source.src_a.data_format.name} -> "
    f"{output.data_format.name} needs a typecast",
)

NO_TINY_TILE_BFP8_OUTPUT = reject(
    lambda output, source: is_tiny_tile_bfp8(output),
    "Bfp8_b does not support tiny tiles",
)

WH_BH_FPU_FORMAT_CHECKS = [INT_FPU_REQUIRES_DEST_ACC, NO_TINY_TILE_BFP8_INPUT]

WH_BH_PACK_FORMAT_CHECKS = [INTEGER_PACK_NEEDS_TYPECAST, NO_TINY_TILE_BFP8_OUTPUT]

# llk_unpack_A.h static_asserts it ("Not supported configuration when unpacking to dest!")
DATACOPY_ACC_NOT_TO_DEST = reject(
    lambda s, a, b: s.acc_to_dest == AccToDest.Yes
    and s.unpack_to_dest == UnpackToDest.Yes,
    "Datacopy acc_to_dest is not supported with unpack_to_dest",
)


def tilize_no_bfp8_input(*tilize_unpackers):
    # test_unpack_tilize.py skips a Bfp8_b input: its shared exponents don't survive a row-major read
    return reject(
        lambda node, config: isinstance(node.unpacker, tilize_unpackers)
        and node.src_a.data_format == DataFormat.Bfp8_b,
        "tilize unpackers do not support a Bfp8_b input",
    )


# Block-max in0 formats that pass on WH and BH; Float16, Bfp8_b and Fp8_e4m3 fail
BLOCK_MAX_IN0_FORMATS = (DataFormat.Float16_b, DataFormat.Float32)


def block_max_in0_formats(*block_max_unpackers):
    return reject(
        lambda node, config: isinstance(node.unpacker, block_max_unpackers)
        and node.src_a.data_format not in BLOCK_MAX_IN0_FORMATS,
        "block-max reduces support only Float16_b and Float32 in0",
    )


def datacopy_acc_no_uint16(datacopy_fpu):
    # llk_math_eltwise_unary_datacopy.h asserts "acc_to_dest broadcast needs a set dst_format other than UInt16"
    return reject(
        lambda node, config: isinstance(node.fpu, datacopy_fpu)
        and node.acc_to_dest == AccToDest.Yes
        and node.unpack_A_dst == DataFormat.UInt16,
        "Datacopy acc_to_dest does not support UInt16",
    )


def check_no_reduce_pack_untilize(schema, arch):
    # The reduce mask doesn't hold under _llk_pack_untilize_ for a column or scalar reduce
    if any(getattr(p, "packer", None) == "PackUntilize" for p in schema.pack) and any(
        getattr(m, "operation", None) == "Reduce"
        and getattr(m, "reduce_dim", None) != ReduceDimension.Row
        for m in schema.math
    ):
        raise ValueError(
            f"a column or scalar Reduce cannot be packed with PackUntilize on {arch}"
        )


def _pack_sfpu_overlap(pipeline):
    # Both threads drive the one SFPU (LRegs, lane flags, programmable constants), and the fuser has
    # no handshake between them around it, so a pack-thread SFPU op must not overlap a math-thread
    # one. Under SyncHalf the math thread works on the next block while the pack thread runs; and it
    # starts later operations unless one of them waits for the packer (needs_pack_sync).
    def has_sfpu(nodes):
        return any(isinstance(n, SfpuNode) for n in nodes)

    for k, op in enumerate(pipeline):
        if not has_sfpu(op.pack_nodes):
            continue
        if op.dest_sync == DestSync.Half and has_sfpu(op.math_nodes):
            return f"Operation {op.stage_id}: pack-thread SFPU with math-thread SFPU needs SyncFull"
        for later in pipeline[k + 1 :]:
            if later.needs_pack_sync:
                break
            if has_sfpu(later.math_nodes):
                return (
                    f"Operation {later.stage_id}: math-thread SFPU can overlap operation "
                    f"{op.stage_id}'s pack-thread SFPU (no input from an earlier pack in between)"
                )
    return None


WH_BH_PIPELINE_CHECKS = [
    # The math and pack dest sync are initialized once, in the first operation
    reject(
        lambda pipeline, config: len({op.dest_sync for op in pipeline}) != 1,
        "dest_sync must be the same for every operation",
    ),
    reject(
        lambda pipeline, config: _pack_sfpu_overlap(pipeline) is not None,
        lambda pipeline, config: _pack_sfpu_overlap(pipeline),
    ),
]


UNARY_SFPU_CHECKS = [
    reject(
        lambda s, tile, acc: s.iterations == "tile"
        and tile.tile_dims not in SFPU_TILE_SIZES,
        lambda s, tile, acc: f"iterations: tile requires an SFPU tile shape, got {tile.tile_dims}",
    ),
    reject(
        lambda s, tile, acc: s.iterations != "tile"
        and s.iterations * 32 > tile.total_tile_size(),
        lambda s, tile, acc: f"UnarySfpu iterations={s.iterations} exceeds tile shape {tile.tile_dims}; use iterations: tile to process one tile",
    ),
    reject(
        lambda s, tile, acc: any(
            p is not None
            for p in (s.dropout_probability, s.dropout_scale, s.dropout_seed)
        )
        and s.operation.name not in s._dropout_ops,
        lambda s, tile, acc: f"dropout_* parameters are not supported for {s.operation.name} on this architecture",
    ),
]

BINARY_SFPU_CHECKS = [
    reject(
        lambda s, tile, acc: s.sign_magnitude is not None
        and (s.type != "BinarySfpu" or s.operation.name not in s._sign_magnitude_ops),
        lambda s, tile, acc: f"sign_magnitude is not supported for {s.operation.name} on this architecture",
    ),
]

TOPK_SFPU_CHECKS = [
    reject(lambda s, tile, acc: acc, "TopKSfpu requires dest_acc: false"),
    reject(
        lambda s, tile, acc: tile.tile_dims != (32, 32),
        "TopKSfpu requires full 32x32 tiles",
    ),
    reject(
        lambda s, tile, acc: s.block_size != TOPK_BLOCK_SIZE,
        f"TopKSfpu requires block_size {TOPK_BLOCK_SIZE} ({TOPK_DEST_TILES} contiguous tiles)",
    ),
]

TOPK_PLAN_CHECKS = [
    reject(
        lambda s, call, written: call.dest != 0,
        "TopKSfpu requires every resolved dest origin to be 0",
    ),
    reject(
        lambda s, call, written: not set(range(TOPK_DEST_TILES)) <= written,
        lambda s, call, written: (
            f"TopKSfpu requires dest tiles 0-{TOPK_DEST_TILES - 1} to be initialized in each bank "
            f"before execution; missing tiles: {sorted(set(range(TOPK_DEST_TILES)) - written)}"
        ),
    ),
]


ELTWISE_DIMS = lambda a, b: (min(a[0], b[0]), min(a[1], b[1]))
MATMUL_DIMS = lambda a, b: (a[0], b[1])
SRC_A_DIMS = lambda a, b: a


def parse_sfpu_operation(value, supported_ops, kind: str) -> MathOperation:
    if isinstance(value, str):
        try:
            value = MathOperation[value]
        except KeyError:
            valid_ops = sorted(op.name for op in supported_ops)
            raise ValueError(
                f"Unknown operation: {value}, expected one of: {', '.join(valid_ops)}"
            )
    if not isinstance(value, MathOperation):
        raise ValueError(f"Invalid operation: {value}")
    if value not in supported_ops:
        valid_ops = sorted(op.name for op in supported_ops)
        raise ValueError(
            f"{value.name} is not a supported {kind} SFPU operation, expected one of: {', '.join(valid_ops)}"
        )
    return value


class BlockSchema(BaseModel):
    block_size: Annotated[List[int], Field(min_length=2, max_length=2)] = [32, 32]
    block_tiles: Optional[
        Tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    ] = None

    @model_validator(mode="after")
    def validate_block_units(self):
        if self.block_tiles is not None and "block_size" in self.model_fields_set:
            raise ValueError("Specify either block_size or block_tiles, not both")
        return self

    def resolve_block_size(self, tile_r: int, tile_c: int):
        if self.block_tiles is not None:
            rows, cols = self.block_tiles
            self.block_size = [rows * tile_r, cols * tile_c]


class UnarySfpuMathSchema(BlockSchema):
    """Base schema for unary SFPU math nodes (type="UnarySfpu").

    Each architecture subclass sets _sfpu_cls (runtime SFPU class).
    Subclasses can add field validators for arch-specific operation checks.
    """

    model_config = ConfigDict(extra="forbid")

    _sfpu_cls: ClassVar = None
    _sfpu_ops: ClassVar[set] = set()
    _dropout_ops: ClassVar[set[str]] = set()
    _checks: ClassVar[list] = UNARY_SFPU_CHECKS

    type: Literal["UnarySfpu"]
    operation: MathOperation
    approximation_mode: ApproximationMode = ApproximationMode.No
    iterations: Literal[8, 16, 32, "tile"] = 8
    fill_const_value: float = 1.0
    # Dropout only. The golden is exact only at p = 0 (keep x * scale) and p = 1 (drop all).
    dropout_probability: Optional[Literal[0, 1]] = None
    dropout_scale: Optional[float] = None
    dropout_seed: Optional[Annotated[int, Field(ge=0, le=0xFFFFFFFF)]] = None
    indexes: Optional[Union[str, IndexesSchema]] = None

    @field_validator("operation", mode="before")
    @classmethod
    def parse_operation(cls, v):
        return parse_sfpu_operation(v, cls._sfpu_ops, "unary")

    def to_node(self, operands):
        sfpu = type(self)._sfpu_cls(
            self.operation,
            self.approximation_mode,
            self.iterations,
            self.fill_const_value,
        )
        for name in ("dropout_probability", "dropout_scale", "dropout_seed"):
            if getattr(self, name) is not None:
                setattr(sfpu, name, getattr(self, name))
        return SfpuNode(sfpu=sfpu, index_spec=self.indexes)

    def get_output_dimensions(self, operands) -> Optional[Tuple[int, int]]:
        return None


class TopKSfpuMathSchema(BaseModel):
    """Four-tile TopK network with independent value and index payloads."""

    model_config = ConfigDict(extra="forbid")

    _sfpu_cls: ClassVar = None
    _sfpu_ops: ClassVar[set] = {
        MathOperation.TopKLocalSort,
        MathOperation.TopKMerge,
        MathOperation.TopKRebuild,
    }
    _checks: ClassVar[list] = TOPK_SFPU_CHECKS
    _plan_checks: ClassVar[list] = TOPK_PLAN_CHECKS

    type: Literal["TopKSfpu"]
    operation: MathOperation
    k: Literal[4, 8, 16, 32, 64] = 32
    descending: bool = True
    m_iter: int = Field(default=0, ge=0, le=TOPK_MAX_M_ITER)
    skip_second: bool = False
    indexes: Optional[Union[str, IndexesSchema]] = None
    block_size: Annotated[List[int], Field(min_length=2, max_length=2)] = (
        TOPK_BLOCK_SIZE
    )

    @field_validator("operation", mode="before")
    @classmethod
    def parse_operation(cls, value):
        return parse_sfpu_operation(value, cls._sfpu_ops, "TopK")

    def to_node(self, operands):
        return SfpuNode(
            type(self)._sfpu_cls(
                self.operation, self.k, self.descending, self.m_iter, self.skip_second
            ),
            index_spec=self.indexes,
        )

    def get_output_dimensions(self, operands):
        return None


class BinarySfpuMathSchema(BlockSchema):
    """Base schema for binary SFPU math nodes (type="BinarySfpu").

    Each architecture subclass sets _sfpu_cls (runtime SFPU class).
    Subclasses can add field validators for arch-specific operation checks.
    """

    model_config = ConfigDict(extra="forbid")

    _sfpu_cls: ClassVar = None
    _sfpu_ops: ClassVar[set] = set()
    _sign_magnitude_ops: ClassVar[set[str]] = {"SfpuElwadd", "SfpuElwsub"}
    _checks: ClassVar[list] = BINARY_SFPU_CHECKS

    type: Literal["BinarySfpu"]
    operation: MathOperation
    approximation_mode: ApproximationMode = ApproximationMode.No
    iterations: Literal[8, 32] = 8
    sign_magnitude: Optional[bool] = None
    indexes: Optional[Union[str, IndexesSchema]] = None

    @field_validator("operation", mode="before")
    @classmethod
    def parse_operation(cls, v):
        return parse_sfpu_operation(v, cls._sfpu_ops, "binary")

    def to_node(self, operands):
        sfpu = type(self)._sfpu_cls(
            self.operation,
            self.approximation_mode,
            self.iterations,
        )
        if self.sign_magnitude is not None:
            sfpu.sign_magnitude = self.sign_magnitude
        return SfpuNode(sfpu=sfpu, index_spec=self.indexes)

    def get_output_dimensions(self, operands) -> Optional[Tuple[int, int]]:
        return None


class TernarySfpuMathSchema(BinarySfpuMathSchema):
    """Base schema for ternary SFPU math nodes (type="TernarySfpu")."""

    type: Literal["TernarySfpu"]
    iterations: Literal[8] = 8

    @field_validator("operation", mode="before")
    @classmethod
    def parse_operation(cls, v):
        return parse_sfpu_operation(v, cls._sfpu_ops, "ternary")


class FpuMathSchemaBase(BlockSchema):
    """Base schema for FPU math nodes (type="Fpu").

    Each architecture subclass sets _fpu_map, _unpacker_map, and _output_dims
    to wire in its arch-specific dicts — no method overrides needed.
    """

    model_config = ConfigDict(extra="forbid")

    _fpu_map: ClassVar[dict] = {}
    _unpacker_map: ClassVar[dict] = {}
    _output_dims: ClassVar[dict] = {}
    _dest_tile_shape: Optional[TileShape] = None
    _dest_acc: bool = False

    type: Literal["Fpu"]
    operation: str
    unpacker: Optional[str] = None
    broadcast_type: BroadcastType = BroadcastType.None_
    reuse_dest: EltwiseBinaryReuseDestType = EltwiseBinaryReuseDestType.NONE
    reduce_pool: Optional[ReducePool] = None
    reduce_dim: Optional[ReduceDimension] = None
    acc_to_dest: AccToDest = AccToDest.No
    transpose_within_face: Transpose = Transpose.No
    transpose_faces: Transpose = Transpose.No
    math_fidelity: MathFidelity = MathFidelity.LoFi
    unpack_to_dest: UnpackToDest = UnpackToDest.No
    dense_tiles: bool = False
    in0: Optional[str] = None
    in1: Optional[str] = None
    indexes: Optional[Union[str, IndexesSchema]] = None

    @property
    def has_transpose(self) -> bool:
        return (
            self.transpose_faces == Transpose.Yes
            or self.transpose_within_face == Transpose.Yes
        )

    @field_validator("operation", mode="after")
    @classmethod
    def validate_operation(cls, v):
        if v not in cls._fpu_map:
            valid_ops = sorted(cls._fpu_map.keys())
            raise ValueError(
                f"Unknown FPU operation: {v}, expected one of: {', '.join(valid_ops)}"
            )
        return v

    @field_validator("unpacker", mode="after")
    @classmethod
    def validate_unpacker(cls, v):
        if v is not None and v not in cls._unpacker_map:
            valid_ops = sorted(cls._unpacker_map.keys())
            raise ValueError(
                f"Unknown unpacker: {v}, expected one of: {', '.join(valid_ops)}"
            )
        return v

    @field_validator("math_fidelity", mode="before")
    @classmethod
    def parse_math_fidelity(cls, v):
        if isinstance(v, MathFidelity):
            return v
        if isinstance(v, str):
            try:
                return MathFidelity[v]
            except KeyError:
                pass
        return v

    def to_node(self, operands):
        src_a = None
        if self.in0 is not None:
            src_a = operands.get(self.in0)
        src_b = None
        if self.in1 is not None:
            src_b = operands.get(self.in1)

        factory, checks = type(self)._fpu_map[self.operation]

        validate_checks(DENSE_TILES_CHECKS, self, src_a, src_b)

        if self.unpacker is not None:
            _, unpacker_checks = type(self)._unpacker_map[self.unpacker]
            validate_checks(unpacker_checks, self, src_a, src_b)

        validate_checks(checks, self, src_a, src_b)

        fpu = factory(self)

        kwargs = {
            "transpose_within_face": self.transpose_within_face,
            "transpose_faces": self.transpose_faces,
            "broadcast_type": self.broadcast_type,
            "reuse_dest": self.reuse_dest,
            "math_fidelity": self.math_fidelity,
            "acc_to_dest": self.acc_to_dest,
            "unpack_to_dest": self.unpack_to_dest,
            "dense_tiles": self.dense_tiles,
        }
        if self.unpacker is not None:
            unpacker_factory, _ = type(self)._unpacker_map[self.unpacker]
            kwargs["unpacker"] = unpacker_factory(self)

        return FpuNode(
            fpu=fpu, src_a=src_a, src_b=src_b, index_spec=self.indexes, **kwargs
        )

    def get_output_dimensions(self, operands) -> Optional[Tuple[int, int]]:
        fn = type(self)._output_dims.get(self.operation)
        if fn is None or self.in0 is None:
            return None
        src_a = operands.get(self.in0).dimensions
        src_b = operands.get(self.in1).dimensions if self.in1 is not None else src_a
        return fn(src_a, src_b)


class PackSchema(BlockSchema):
    model_config = ConfigDict(extra="forbid")

    _packer_map: ClassVar[dict] = {}

    type: Literal["Pack"] = "Pack"
    output: str = Field(..., min_length=1)
    packer: str
    pack_relu: PackerReluType = PackerReluType.NoRelu
    relu_threshold: float = 0.0
    pack_l1_accumulation: L1Accumulation = L1Accumulation.No
    indexes: Optional[Union[str, IndexesSchema]] = None

    @field_validator("packer", mode="after")
    @classmethod
    def validate_packer(cls, v):
        if v not in cls._packer_map:
            valid_ops = sorted(cls._packer_map.keys())
            raise ValueError(
                f"Unknown packer: {v}, expected one of: {', '.join(valid_ops)}"
            )
        return v

    def to_node(self, operands):
        output = operands.get(name=self.output)
        output.is_output = True

        packer_cls, checks = type(self)._packer_map[self.packer]
        validate_checks(checks, self, output)

        return PackNode(
            packer=packer_cls(),
            output=output,
            pack_relu=self.pack_relu,
            relu_threshold=self.relu_threshold,
            pack_l1_accumulation=self.pack_l1_accumulation,
            index_spec=self.indexes,
        )


class OperationSchemaBase(BaseModel):
    """Base schema for a fused operation: one or more math nodes and one or more packs.

    Each architecture subclass adds its own math and pack list fields. Blackhole also
    overrides _arch_validate() to reject mixed unpackers with UnpackerTilizeA, and
    _arch_kwargs() to forward the bh_tilize flag to L1Operation.
    """

    model_config = ConfigDict(extra="forbid")

    dest_consuming_operations: ClassVar[frozenset] = frozenset()
    _fpu_format_checks: ClassVar[list] = []
    _pack_format_checks: ClassVar[list] = []
    _pipeline_checks: ClassVar[list] = []

    dest_sync: DestSync = DestSync.Half
    pack: List[PackSchema] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_operation(self) -> "OperationSchemaBase":
        if not self.pack_schemas:
            raise ValueError("pack list must contain at least one Pack entry")
        if not isinstance(self.pack[-1], PackSchema):
            raise ValueError("pack list must end with a Pack entry")

        self._validate_dest_consumers()
        self._arch_validate()
        return self

    def _validate_dest_consumers(self):
        first = self.math[0] if self.math else None
        operation = getattr(first, "operation", None)
        reuses_dest = (
            getattr(first, "reuse_dest", None) is not None
            and first.reuse_dest != EltwiseBinaryReuseDestType.NONE
        )
        if operation in type(self).dest_consuming_operations or reuses_dest:
            raise ValueError(
                f"{operation} cannot be the first math operation: "
                "Dst must already contain data"
            )

        # A reduce writes partial results across the whole Dst tile and relies on the packer's reduce mask to drop
        # everything outside the reduced row or column; a TransposeDest after it moves those datums into the result
        reduces = ("Reduce", "ReduceBlockMax", "ReduceBlockMaxRuntime")
        ops = [getattr(m, "operation", None) for m in self.math]
        for i, op in enumerate(ops):
            if op == "TransposeDest" and any(o in reduces for o in ops[:i]):
                raise ValueError(
                    "TransposeDest cannot follow a reduce in the same operation"
                )

        sfpu = (UnarySfpuMathSchema, BinarySfpuMathSchema, TopKSfpuMathSchema)
        for i, m in enumerate(list(self.math) + list(self.pack)):
            if isinstance(m, sfpu) and any(
                o in ("ReduceBlockMax", "ReduceBlockMaxRuntime") for o in ops[:i]
            ):
                raise ValueError(
                    "an SFPU operation cannot follow a block-max reduce in the same operation"
                )

    @property
    def pack_schemas(self) -> List[PackSchema]:
        """The Pack entries of this operation, without the interleaved SFPU nodes."""
        return [entry for entry in self.pack if isinstance(entry, PackSchema)]

    def _arch_validate(self):
        pass

    def _arch_kwargs(self) -> dict:
        return {}

    def _resolve_output_tile_shape(self, operands) -> TileShape:
        """Resolve the output/dest tile shape for this operation.

        For most ops, all operands share the same tile shape. For matmul,
        output tile shape derives from input tile shapes: out_rows = in0_rows,
        out_cols = in1_cols.
        """
        output_tile_shapes = []

        for m in self.math:
            if getattr(m, "in0", None) is None:
                continue
            src_a_ts = operands.get(m.in0).tile_shape
            src_b_ts = operands.get(m.in1).tile_shape if m.in1 is not None else src_a_ts

            if m.operation in ("Matmul", "MatmulNoMop"):
                out_tile_dims = (
                    src_a_ts.total_row_dim(),
                    src_b_ts.total_col_dim(),
                )
                output_tile_shapes.append(construct_tile_shape(out_tile_dims))
            else:
                if src_a_ts.tile_dims != src_b_ts.tile_dims:
                    raise ValueError(
                        f"in0 tile shape {src_a_ts.tile_dims} != in1 tile shape "
                        f"{src_b_ts.tile_dims} for {m.operation}"
                    )
                out_tile_dims = src_a_ts.tile_dims
                if m.operation == "Reduce" and m.dense_tiles:
                    out_tile_dims = reduce_dense_output_tile_dims(
                        out_tile_dims, m.reduce_dim
                    )
                output_tile_shapes.append(construct_tile_shape(out_tile_dims))

        if not output_tile_shapes:
            output_tile_shapes = [
                operands.get(e.output).tile_shape for e in self.pack_schemas
            ]

        first = output_tile_shapes[0]
        for ts in output_tile_shapes[1:]:
            if ts.tile_dims != first.tile_dims:
                raise ValueError(
                    f"All math nodes must produce the same output tile shape. "
                    f"Got {first.tile_dims} and {ts.tile_dims}"
                )

        for entry in self.pack_schemas:
            pack_ts = operands.get(entry.output).tile_shape
            if pack_ts.tile_dims != first.tile_dims:
                raise ValueError(
                    f"Pack output '{entry.output}' tile shape {pack_ts.tile_dims} "
                    f"does not match computed output tile shape {first.tile_dims}"
                )

        return first

    def to_l1_operation(self, operands, config):
        dest_acc = config.dest_acc.value
        tile_shape = self._resolve_output_tile_shape(operands)
        all_schemas = list(self.math) + list(self.pack)
        for schema in all_schemas:
            validate_checks(
                getattr(schema, "_checks", ()), schema, tile_shape, dest_acc
            )

        tile_r = tile_shape.total_row_dim()
        tile_c = tile_shape.total_col_dim()

        capacity = dest_tile_capacity(tile_shape, self.dest_sync, config)

        def node_block_dims(schema):
            if isinstance(schema, BlockSchema):
                schema.resolve_block_size(tile_r, tile_c)
            block_r, block_c = schema.block_size
            if block_r % tile_r != 0 or block_c % tile_c != 0:
                raise ValueError(
                    f"block_size ({schema.block_size}) must be a multiple of tile "
                    f"dimensions ({tile_r}, {tile_c})"
                )
            return (block_c // tile_c, block_r // tile_r)

        # Each node may use its own block_size; the shared dest bank spans the
        # per-axis max. Nodes address dest tiles through their index_spec arrays.
        for schema in all_schemas:
            if getattr(schema, "iterations", None) == "tile":
                schema.iterations = tile_shape.total_tile_size() // 32
        node_dims = [node_block_dims(s) for s in all_schemas]
        bank_x = max(nx for nx, _ in node_dims)
        bank_y = max(ny for _, ny in node_dims)
        if bank_x * bank_y > capacity:
            raise ValueError(
                f"block bank needs {bank_x * bank_y} dest tiles but only "
                f"{capacity} fit (dest_sync={self.dest_sync.name}, "
                f"dest_acc={dest_acc})"
            )

        for m in self.math:
            if isinstance(m, FpuMathSchemaBase):
                m._dest_tile_shape = tile_shape
                m._dest_acc = dest_acc

        pack_nodes = []
        for i, p in enumerate(self.pack):
            try:
                pack_nodes.append(p.to_node(operands))
            except ValueError as e:
                raise ValueError(f"Pack entry {i + 1}\n    {e}") from None

        math_ops = []
        for i, m in enumerate(self.math):
            node_type = getattr(m, "type", type(m).__name__)
            try:
                math_ops.append(m.to_node(operands))
            except ValueError as e:
                raise ValueError(f"Math node {i + 1} ({node_type})\n    {e}") from None

        for schema, node in zip(all_schemas, math_ops + pack_nodes):
            node.block_tiles_x = schema.block_size[1] // tile_c
            node.block_tiles_y = schema.block_size[0] // tile_r

        has_sfpu = any(isinstance(node, SfpuNode) for node in math_ops)
        has_fpu = any(isinstance(node, FpuNode) for node in math_ops)
        if has_sfpu and not has_fpu:
            dims = tile_shape.tile_dims
            if dims not in SFPU_TILE_SIZES:
                raise ValueError(
                    f"Tile shape {dims} is not supported for SFPU operations. "
                    f"Supported: {format_tile_dims(sorted(SFPU_TILE_SIZES))}"
                )

        max_out_dims = self._calculate_max_output_dimensions(operands)

        kwargs = {
            "tile_shape": tile_shape,
            "dest_sync": self.dest_sync,
        }
        kwargs.update(self._arch_kwargs())

        return L1Operation(
            math_nodes=math_ops,
            pack_nodes=pack_nodes,
            max_output_dimensions=max_out_dims,
            **kwargs,
        )

    def validate_plan(self, operation, blocks):
        checks = {
            node: (schema, schema._plan_checks)
            for schema, node in zip(
                self.math + self.pack, operation.math_nodes + operation.pack_nodes
            )
            if getattr(schema, "_plan_checks", ())
        }
        if not checks:
            return
        for block in blocks:
            for bank in block.bank.bank_assignments():
                validate_bank_checks(block, bank, checks)

    def validate_formats(self, operation, config, blocks):
        errors = []
        for index, node in enumerate(operation.math_nodes, start=1):
            if not isinstance(node, FpuNode):
                continue
            try:
                validate_checks(type(self)._fpu_format_checks, node, config)
            except ValueError as e:
                errors.append(f"Math node {index} (Fpu)\n    {e}")
        sources = {}
        for block in blocks:
            for node, producers in block.dest_sources.items():
                sources.setdefault(node, set()).update(producers)
        for index, node in enumerate(operation.pack_nodes, start=1):
            if not isinstance(node, PackNode):
                continue
            try:
                for source in sources.get(node, {None}):
                    validate_checks(type(self)._pack_format_checks, node.output, source)
            except ValueError as e:
                errors.append(f"Pack entry {index}\n    {e}")
        packs = [n for n in operation.pack_nodes if isinstance(n, PackNode)]
        if (
            operation.reduce_dim is not None
            and len({n.output.data_format for n in packs}) > 1
        ):
            errors.append("packs of a reduce's result must share one output format")
        if errors:
            raise ValueError("\n".join(errors))

    def _calculate_max_output_dimensions(self, operands) -> Tuple[int, int]:
        dims = []
        for m in self.math:
            op_dims = m.get_output_dimensions(operands)
            if op_dims is not None:
                dims.append(op_dims)

        if not dims:
            dims = [operands.get(e.output).dimensions for e in self.pack_schemas]

        bound_r = min(d[0] for d in dims)
        bound_c = min(d[1] for d in dims)
        return (bound_r, bound_c)


def validate_bank_checks(block, bank, checks):
    """Plan predicates receive the call and tiles written by earlier nodes in this bank."""
    written = set()
    for planned in block.nodes:
        schema, rules = checks.get(planned.node, (None, ()))
        calls = planned.loop.calls(bank) if rules and planned.role != "unpack" else ()
        for call in calls:
            validate_checks(rules, schema, call, written)
        if planned.role in ("math", "sfpu"):
            written.update(planned.dest_tiles((bank,), ("dest",)))


def validate_pipeline(pipeline, config, schemas):
    """Resolve synchronization and validate each operation's plan and formats once."""
    config.quasar_unpack_to_dest = (
        config.architecture == ChipArchitecture.QUASAR
        and any(
            isinstance(node, FpuNode) and node.unpack_to_dest.value
            for operation in pipeline
            for node in operation.math_nodes
        )
    )
    if config.quasar_unpack_to_dest:
        if config.quasar_use_dvalid:
            raise ValueError("Quasar unpack_to_dest requires quasar_use_dvalid: false")
        if len({operation.dest_sync for operation in pipeline}) != 1:
            raise ValueError("Quasar unpack_to_dest requires a uniform dest_sync")

    if schemas:
        validate_checks(type(schemas[0])._pipeline_checks, pipeline, config)

    plans = []
    for operation, schema in zip(pipeline, schemas):
        try:
            blocks = plan_pipeline(
                operation,
                config,
                unpack_to_dest_sync=config.quasar_unpack_to_dest,
            )
            schema.validate_plan(operation, blocks)
            infer_operation_formats(operation, config, blocks)
            schema.validate_formats(operation, config, blocks)
        except ValueError as e:
            raise ValueError(f"Operation {operation.stage_id}\n{indent(str(e), '  ')}")
        plans.append(blocks)
    validate_pipeline_formats(pipeline, config)
    return plans
