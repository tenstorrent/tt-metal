# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import os
import re
from pathlib import Path
from textwrap import indent
from typing import Annotated, Dict, List, Literal, Optional, Tuple

import yaml
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_generator import resolve_intervals
from helpers.tile_constants import validate_tile_dimensions
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .format_inference import supported_operand_formats
from .fuser_config import FuserConfig, GlobalConfig
from .operand import OperandRegistry
from .validator import INDEX_SLOT_NAMES, IndexesSchema, validate_pipeline

FUSER_CONFIG_DIR = (
    Path(os.environ.get("LLK_HOME", ".")) / "tests" / "python_tests" / "fuser" / "tests"
)

from helpers.chip_architecture import get_chip_architecture

from .arch_common import _get_parser

arch = get_chip_architecture()
OperationSchema = _get_parser().OperationSchema
YAML_SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


LOOP_FACTOR_ENV = "LLK_PERF_LOOP_FACTOR"


def resolve_loop_factor(yaml_value: int) -> int:
    raw = os.environ.get(LOOP_FACTOR_ENV)
    if raw is None or raw == "":
        return yaml_value
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{LOOP_FACTOR_ENV}={raw!r} is not an integer") from None
    if value < 1:
        raise ValueError(f"{LOOP_FACTOR_ENV}={raw!r} must be >= 1")
    return value


def _format_loc(loc):
    parts = []
    i = 0
    while i < len(loc):
        part = loc[i]
        if isinstance(part, int):
            parent = parts[-1] if parts else ""
            ordinal = part + 1
            if parent == "operations":
                parts[-1] = f"Operation {ordinal}"
            elif parent == "math":
                parts[-1] = f"Math node {ordinal}"
            elif parent == "pack":
                parts[-1] = f"Pack entry {ordinal}"
            elif parent == "operands":
                parts[-1] = f"Operand {ordinal}"
            else:
                parts[-1] = f"{parent}[{part}]"
        elif isinstance(part, str):
            is_discriminator = (
                parts
                and parts[-1].startswith(("Math node", "Pack entry"))
                and i + 1 < len(loc)
                and isinstance(loc[i + 1], str)
            )
            if is_discriminator:
                parts[-1] += f" ({part})"
            else:
                parts.append(part)
        i += 1
    return parts


def format_validation_error(error: ValidationError) -> str:
    messages = []
    for err in error.errors():
        loc_parts = _format_loc(err["loc"])
        msg = err["msg"]

        if "Input should be" in msg:
            inp = err.get("input")
            valid_values = re.findall(r"'([^']+)'", msg)
            expected = ", ".join(valid_values) if valid_values else msg
            error_msg = f"got '{inp}', expected: {expected}"
        elif "Extra inputs are not permitted" in msg:
            error_msg = "unknown field"
        elif "Field required" in msg:
            error_msg = "required field"
        else:
            error_msg = msg.removeprefix("Value error, ")

        if not loc_parts:
            messages.append(error_msg)

        for i, part in enumerate(loc_parts):
            indent = "  " * i
            if i == len(loc_parts) - 1:
                messages.append(f"{indent}{part}: {error_msg}")
            else:
                messages.append(f"{indent}{part}")

    return "\n".join(messages)


Interval = Annotated[Tuple[float, float], Field(min_length=2, max_length=2)]


class StimuliDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include: Annotated[List[Interval], Field(min_length=1)]
    exclude: List[Interval] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def expand_shorthand(cls, value):
        if type(value) in (int, float):
            return {"include": [value]}
        if isinstance(value, (list, tuple)):
            return {"include": [value]}
        return value

    @field_validator("include", "exclude", mode="before")
    @classmethod
    def expand_points(cls, intervals):
        if not isinstance(intervals, (list, tuple)):
            return intervals
        return [
            (interval, interval) if type(interval) in (int, float) else interval
            for interval in intervals
        ]

    @model_validator(mode="after")
    def validate_domain(self) -> "StimuliDefinition":
        self.resolved()
        return self

    def resolved(self) -> List[Tuple[float, float]]:
        return resolve_intervals(self.include, self.exclude)


class OperandDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    dims: Annotated[Tuple[int, int], Field(min_length=2, max_length=2)]
    format: DataFormat
    stimuli: Optional[StimuliDefinition] = None
    atol: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    rtol: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    # Optional per-operand tile geometry (rows, cols). Defaults to a full 32x32 tile
    # (4 faces). Use (16, 32) for a 16x32 tiny tile (num_faces=2, one face-row).
    tile_dims: Optional[
        Annotated[Tuple[int, int], Field(min_length=2, max_length=2)]
    ] = None

    @field_validator("dims")
    @classmethod
    def validate_dims(cls, v: List[int]) -> Tuple[int, int]:
        for dim in v:
            if dim <= 0:
                raise ValueError(f"must be positive, got {dim}")
        return tuple(v)

    @field_validator("tile_dims", mode="before")
    @classmethod
    def validate_tile_dims(cls, v):
        if v is None:
            return v
        v = tuple(v)
        validate_tile_dimensions(v)
        return v

    @model_validator(mode="after")
    def validate_dims_align_to_tiles(self) -> "OperandDefinition":
        tile_r, tile_c = self.tile_dims if self.tile_dims is not None else (32, 32)
        if self.dims[0] % tile_r != 0:
            raise ValueError(
                f"dims[0]={self.dims[0]} must be a multiple of tile row dimension {tile_r}"
            )
        if self.dims[1] % tile_c != 0:
            raise ValueError(
                f"dims[1]={self.dims[1]} must be a multiple of tile column dimension {tile_c}"
            )
        return self

    @field_validator("format", mode="before")
    @classmethod
    def parse_data_format(cls, v):
        if isinstance(v, DataFormat):
            return v
        if isinstance(v, str):
            try:
                return DataFormat[v]
            except KeyError:
                pass
        return v

    @field_validator("format")
    @classmethod
    def validate_data_format(cls, value):
        if value not in supported_operand_formats(arch):
            raise ValueError(f"{value.name} is not supported by the {arch.value} fuser")
        return value


# Keys the sweep reads before loading a case; the case schema never sees them.
ARCH_SUPPORT_KEYS = ("supported_archs", "excluded_archs")
ArchName = Literal["wormhole", "blackhole", "quasar"]


class ArchExclusion(BaseModel):
    """Why a YAML leaves one architecture out: the ISA lacks the feature (isa),
    the LLK or fuser support is not ported yet (not_ported), or the author chose
    not to run it there (author_choice)."""

    model_config = ConfigDict(extra="forbid")

    reason: Literal["isa", "not_ported", "author_choice"]
    detail: str = Field(..., min_length=1)


class ArchSupportSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")

    supported_archs: Optional[List[ArchName]] = None
    excluded_archs: Dict[ArchName, ArchExclusion] = {}

    @model_validator(mode="after")
    def validate_exclusions(self) -> "ArchSupportSchema":
        if self.excluded_archs and self.supported_archs is None:
            raise ValueError("excluded_archs needs supported_archs")
        listed = set(self.excluded_archs) & set(self.supported_archs or ())
        if listed:
            raise ValueError(
                f"excluded_archs names supported architectures: {sorted(listed)}"
            )
        return self

    @classmethod
    def load(cls, test_name: str, definition: dict) -> "ArchSupportSchema":
        try:
            return cls.model_validate(definition)
        except ValidationError as e:
            raise ValueError(
                f"Validation failed for {test_name}:\n{format_validation_error(e)}"
            ) from None


class FuserConfigSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dest_acc: DestAccumulation = DestAccumulation.No
    loop_factor: Annotated[int, Field(ge=1)] = 16
    quasar_use_dvalid: bool = False
    skip_for_perf: bool = False
    indexes: Dict[str, IndexesSchema] = {}
    operands: List[OperandDefinition] = Field(..., min_length=1)
    operations: List[OperationSchema] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_config(self) -> "FuserConfigSchema":
        declared = {op_def.name for op_def in self.operands}
        seen_operands: set[str] = set()

        for op in self.operations:
            inputs = [
                getattr(node, slot, None) for node in op.math for slot in ("in0", "in1")
            ]
            outputs = [entry.output for entry in op.pack_schemas]
            for name in filter(None, inputs + outputs):
                if name not in declared:
                    raise ValueError(
                        f"Operand '{name}' is not declared in the 'operands' section"
                    )
            seen_operands.update(filter(None, inputs))
            for name in outputs:
                if name in seen_operands:
                    raise ValueError(f"cannot use '{name}' as output twice")
                seen_operands.add(name)

        self._resolve_index_refs()
        return self

    def _resolve_index_ref(self, index_spec):
        if index_spec is None:
            return None
        if isinstance(index_spec, str):
            if index_spec not in self.indexes:
                raise ValueError(f"unknown index definition '{index_spec}'")
            return self.indexes[index_spec]
        if index_spec.ref is not None:
            if index_spec.ref not in self.indexes:
                raise ValueError(f"unknown index definition '{index_spec.ref}'")
            base = self.indexes[index_spec.ref]
            merged = {
                slot: getattr(base, slot)
                for slot in INDEX_SLOT_NAMES
                if getattr(base, slot) is not None
            }
            for slot, value in index_spec.slot_overrides().items():
                merged[slot] = value
            return IndexesSchema(**merged)
        return index_spec

    def _resolve_index_refs(self):
        for index_def in self.indexes.values():
            if index_def.ref is not None:
                raise ValueError("'ref' is not allowed in top-level index definitions")
        for op in self.operations:
            for node in op.math:
                if hasattr(node, "indexes") and node.indexes is not None:
                    node.indexes = self._resolve_index_ref(node.indexes)
            for entry in op.pack:
                if hasattr(entry, "indexes") and entry.indexes is not None:
                    entry.indexes = self._resolve_index_ref(entry.indexes)

    def to_fuser_config(self, test_name: str):
        operands = OperandRegistry()

        for op_def in self.operands:
            operands.create(
                name=op_def.name,
                dimensions=op_def.dims,
                data_format=op_def.format,
                intervals=(
                    op_def.stimuli.resolved() if op_def.stimuli is not None else None
                ),
                tile_dims=op_def.tile_dims,
                atol=op_def.atol,
                rtol=op_def.rtol,
            )

        config = GlobalConfig(
            architecture=arch,
            dest_acc=self.dest_acc,
            test_name=test_name,
            loop_factor=resolve_loop_factor(self.loop_factor),
            quasar_use_dvalid=self.quasar_use_dvalid,
            skip_for_perf=self.skip_for_perf,
        )

        pipeline = []
        errors = []
        for i, op in enumerate(self.operations):
            try:
                pipeline.append(op.to_l1_operation(operands, config))
            except ValueError as e:
                errors.append(f"Operation {i + 1}\n{indent(str(e), '  ')}")

        if errors:
            raise ValueError("\n\n".join(errors))

        num_stages = len(pipeline)
        for i, operation in enumerate(pipeline):
            operation.stage_id = i + 1
            operation.needs_pack_sync = any(
                (node.src_a is not None and node.src_a.is_output)
                or (node.src_b is not None and node.src_b.is_output)
                for node in operation.math_nodes
                if hasattr(node, "unpacker") and node.unpacker is not None
            )

        for i, operation in enumerate(pipeline):
            operation.has_pack_consumer = (
                i + 1 < num_stages and pipeline[i + 1].needs_pack_sync
            )

        plans = validate_pipeline(pipeline, config, self.operations)
        return FuserConfig(
            pipeline=pipeline,
            global_config=config,
            operand_registry=operands,
            pipeline_plans=plans,
        )

    @staticmethod
    def resolve_definition_path(test_name: str) -> Path:
        yaml_path = (FUSER_CONFIG_DIR / f"{test_name}.yaml").resolve()
        if not yaml_path.exists():
            yaml_path = (FUSER_CONFIG_DIR / arch.value / f"{test_name}.yaml").resolve()
        if not yaml_path.is_relative_to(FUSER_CONFIG_DIR.resolve()):
            raise ValueError(f"Invalid test name: {test_name}")
        if not yaml_path.exists():
            raise FileNotFoundError(f"File not found: {yaml_path}")

        return yaml_path

    @classmethod
    def load_definition(cls, test_name: str) -> dict:
        yaml_path = cls.resolve_definition_path(test_name)
        with open(yaml_path, "r") as f:
            config_dict = yaml.load(f, Loader=YAML_SAFE_LOADER)

        if not isinstance(config_dict, dict):
            raise ValueError(f"Invalid config in {yaml_path.name}")

        return config_dict

    @classmethod
    def load(cls, test_name: str, config_dict: dict):
        # The sweep handles the architecture keys before loading.
        config_dict = {
            k: v for k, v in config_dict.items() if k not in ARCH_SUPPORT_KEYS
        }

        try:
            schema = cls.model_validate(config_dict)
        except ValidationError as e:
            raise ValueError(
                f"Validation failed for {test_name}:\n{format_validation_error(e)}"
            ) from None

        try:
            return schema.to_fuser_config(test_name)
        except ValueError as e:
            raise ValueError(f"Validation failed for {test_name}:\n{e}") from None
