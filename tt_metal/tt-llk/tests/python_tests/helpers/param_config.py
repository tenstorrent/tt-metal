# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

import inspect
import math
from dataclasses import dataclass
from itertools import product
from typing import Iterator, List, Optional, Tuple, Union

import pytest
from helpers.tile_shape import construct_tile_shape
from typing_extensions import deprecated

from .constraints import (
    _quasar_effective_sfpu_format,
    _quasar_fpu_source_format,
    is_valid_quasar_fpu_path,
    is_valid_quasar_packer_conversion,
    is_valid_quasar_unpack_to_dest,
    quasar_sfpu_hardware_format,
)
from .data_format_inference import _dest_acc_flag, effective_dest_acc
from .format_config import (
    DataFormat,
    FormatConfig,
    InputOutputFormat,
)
from .golden_generators import TILE_DIMENSIONS
from .llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    MathOperation,
)

RUNTIME_AXES_MARK = "runtime_axes"


class _RuntimeMarker:
    """Wrapper that tags a parameter value as runtime only."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def runtime(value):
    """Mark a parametrize value as runtime only so compile producer can deduplicate it.

    Wrapped values are excluded from the compile key: test variants that differ only in
    ``runtime()`` parameters share an ELF and are collapsed to a single compilation.
    """
    return _RuntimeMarker(value)


def flat_axes(names: Tuple[str, ...], combinations: List[tuple]) -> dict:
    """Split a list of combination tuples into flat, dependent ``parametrize`` axes.

    ``names[i]`` names column ``i`` of every tuple. The returned dict is meant to be
    splatted into ``parametrize(**flat_axes(...))``: every axis is a callable that
    depends on all earlier axes and returns the values the combinations allow for
    them, so the cross product equals ``combinations`` as a set of cases (the order
    can differ: cases are grouped by first-seen value) while each parameter keeps its harness name. Columns wrapped in
    ``runtime()`` stay runtime-only axes.
    """
    runtime_columns = {
        i
        for i in range(len(names))
        if any(isinstance(combo[i], _RuntimeMarker) for combo in combinations)
    }

    def plain(value):
        return value.value if isinstance(value, _RuntimeMarker) else value

    def _same_value(a, b):
        # Same type too, so 0/False and 1/1.0 stay separate cases.
        return type(a) is type(b) and a == b

    # Prefix tree: node = [(value, child_node), ...] in first-seen order.
    root: list = []
    for combo in combinations:
        node = root
        for value in (plain(item) for item in combo):
            for seen, child in node:
                if _same_value(seen, value):
                    node = child
                    break
            else:
                child = []
                node.append((value, child))
                node = child

    def make_axis(index: int):
        def axis(*prefix):
            node = root
            for value in prefix:
                node = next(child for seen, child in node if _same_value(seen, value))
            return [value for value, _ in node]

        axis.__signature__ = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in names[:index]
            ]
        )
        return runtime(axis) if index in runtime_columns else axis

    return {name: make_axis(i) for i, name in enumerate(names)}


checked_formats_and_dest_acc = {}

DEST_SYNC_TILE_LIMITS = {
    DestSync.Half: 8,
    DestSync.Full: 16,
}


def max_dest_tiles(
    dest_acc: Union[bool, DestAccumulation], dest_sync: DestSync = DestSync.Half
) -> int:
    """Tiles one Dest section holds: DEST_SYNC_TILE_LIMITS[dest_sync], halved at a 32-bit Dest."""
    return DEST_SYNC_TILE_LIMITS[dest_sync] // (2 if _dest_acc_flag(dest_acc) else 1)


def quasar_dest_sync_modes(*, is_perf: bool = False) -> List[DestSync]:
    """Dest sync modes a Quasar test sweeps: Half only for perf runs, else Half and Full.

    Non-MX ``perf_matmul_quasar`` is the exception: it also sweeps Full, but only for cases that
    also run at Half (shapes that need a Full section are functional-only).
    """
    return [DestSync.Half] if is_perf else [DestSync.Half, DestSync.Full]


def format_combination_sweep(
    formats: List[DataFormat],
    all_same: bool,
    same_src_reg_format: bool = True,
) -> List[FormatConfig]:
    """
    Generates a list of FormatConfig instances based on the given formats and the 'all_same' flag.
    This is used for pytesting in order to utilize pytest.mark.parametrize to test different format combinations.

    If the 'all_same' flag is set to True, the function returns combinations where all format attributes are the same.
    If the 'all_same' flag is set to False, the function returns all possible combinations of formats for each attribute.
        This is good to use when looking to test on full format flush.

    Parameters:
    formats (List[DataFormat]): A list of formats that are supported for this test. Combinations are generated based on these formats.
    all_same (bool): A flag indicating whether to return combinations with all formats being the same
                     (True) or all possible combinations (False).

    Returns:
    List[FormatConfig]: A list of FormatConfig instances representing the generated format combinations.

    Example:
    >>> format_combination_sweep([DataFormat.Float16, DataFormat.Float32], True)
    [FormatConfig(unpack_src=DataFormat.Float16, unpack_dst=DataFormat.Float16, math=DataFormat.Float16, pack_src=DataFormat.Float16, pack_dst=DataFormat.Float16),
     FormatConfig(unpack_src=DataFormat.Float32, unpack_dst=DataFormat.Float32, math=DataFormat.Float32, pack_src=DataFormat.Float32, pack_dst=DataFormat.Float32)]

    >>> format_combination_sweep([DataFormat.Float16, "Float32"], False)
    [FormatConfig(unpack_src=DataFormat.Float16, unpack_dst=DataFormat.Float16, math=DataFormat.Float16, pack_src=DataFormat.Float16, pack_dst=DataFormat.Float16),
     FormatConfig(unpack_src=DataFormat.Float16, unpack_dst=DataFormat.Float16, math=DataFormat.Float16, pack_src=DataFormat.Float16, pack_dst=DataFormat.Float32),
     ...
     FormatConfig(unpack_src=DataFormat.Float32, unpack_dst=DataFormat.Float32, math=DataFormat.Float32, pack_src=DataFormat.Float32, pack_dst=DataFormat.Float32)]
    """
    if all_same:
        return [
            FormatConfig(
                unpack_A_src=fmt,
                unpack_A_dst=fmt,
                math=fmt,
                pack_src=fmt,
                pack_dst=fmt,
                same_src_format=same_src_reg_format,
            )
            for fmt in formats
        ]
    return [
        FormatConfig(
            unpack_A_src=unpack_src,
            unpack_A_dst=unpack_dst,
            math=math,
            pack_src=pack_src,
            pack_dst=pack_dst,
            same_src_format=same_src_reg_format,
        )
        for unpack_src in formats
        for unpack_dst in formats
        for math in formats
        for pack_src in formats
        for pack_dst in formats
    ]


# When reading this file, keep in mind that parameter means FORMAL PARAMETER and argument means ACTUAL PARAMETER


class UnknownDependenciesError(Exception):
    """Raised when a dependency is not a known parameter."""

    @staticmethod
    def _format_dependencies(dependencies: set[str]) -> str:
        return "\n".join([f"    - {dependency}" for dependency in dependencies])

    @staticmethod
    def _format_parameter(parameter: str, dependencies: set[str]) -> str:
        dependencies_list = UnknownDependenciesError._format_dependencies(dependencies)
        return f"- {parameter} has missing dependencies:\n{dependencies_list}"

    @staticmethod
    def _format_parameters(parameters: dict[str, set[str]]) -> str:
        return "\n".join(
            [
                UnknownDependenciesError._format_parameter(parameter, dependencies)
                for parameter, dependencies in parameters.items()
            ]
        )

    def __init__(self, missing: dict[str, set[str]]):
        self.missing = missing
        parameters_list = UnknownDependenciesError._format_parameters(missing)
        super().__init__(
            f"Following parameters have unknown dependencies:\n{parameters_list}"
        )


class CircularDependencyError(Exception):
    """Raised when a circular dependency is detected."""

    def __init__(self, cycle: list[str]):
        self.cycle = cycle
        super().__init__(f"Circular dependency detected among: \n[{', '.join(cycle)}]")


class ResolutionError(Exception):
    """Raised when a resolution error is detected."""

    def __init__(self, error: Exception):
        self.error = error
        super().__init__(f"Constraint function raised an exception: {error}")


def _param_dependencies(parameter: str, argument: any) -> List[str]:
    """Extract parameter names from a callable using introspection."""
    if callable(argument):
        dependencies = inspect.signature(argument).parameters.keys()
        return list(dependencies)
    return []


def _verify_dependency_map(dependency_map: dict[str, list[str]]) -> None:
    """
    Verifies that all dependencies are known parameters.
    """
    parameters = set(dependency_map.keys())

    missing = {
        parameter: difference
        for parameter, dependencies in dependency_map.items()
        if (difference := set(dependencies) - parameters)
    }

    if missing:
        raise UnknownDependenciesError(missing)


def _compute_dependency_map(**params: any) -> dict[str, list[str]]:
    dependency_map = {
        param: _param_dependencies(param, value) for param, value in params.items()
    }

    _verify_dependency_map(dependency_map)

    return dependency_map


def _compute_dependency_matrix(**params: any) -> list[list[int]]:
    param_idx = {param: idx for idx, param in enumerate(params.keys())}
    dependency_map = _compute_dependency_map(**params)

    return [
        [param_idx[dependency] for dependency in dependency_map[param]]
        for param in params.keys()
    ]


def _find_next_resolvable(matrix: list[list[int]], resolved: list[bool]) -> list[int]:
    """
    Returns a list of indices that became resolvable after one iteration of propagation.
    """

    def _is_resolvable_now(idx: int) -> bool:
        if resolved[idx]:
            return False

        for dep in matrix[idx]:
            if not resolved[dep]:
                return False

        return True

    return [idx for idx in range(len(matrix)) if _is_resolvable_now(idx)]


def _compute_resolution_order(
    parameter_names: list[str], dependency_matrix: list[list[int]]
) -> List[int]:
    """
    Builds a map of parameters used to resolve the constrained cartesian product

    The ordering of the keys in the map is the order in which the parameters are resolved.

    The key (int) is the index of the parameter in the result tuple.
    The values (set[int]) are the indices of the parameters on which the current parameter depends.

    """

    topological = []
    resolved = [False] * len(dependency_matrix)

    while len(topological) < len(dependency_matrix):

        resolvable = _find_next_resolvable(dependency_matrix, resolved)

        if not resolvable:
            unresolved = [
                parameter_names[i]
                for i, is_resolved in enumerate(resolved)
                if not is_resolved
            ]
            raise CircularDependencyError(unresolved)

        for idx in resolvable:
            resolved[idx] = True
            topological.append(idx)

    return topological


def _params_solve_dependencies(**kwargs: any) -> List[Tuple]:
    """
    Compute constrained cartesian product by resolving parameter dependencies.

    Uses recursive backtracking to generate all valid combinations where
    callable parameters can depend on previously resolved parameters.

    Returns:
        List of tuples representing all valid parameter combinations
    """
    parameters = tuple(range(len(kwargs)))
    arguments = tuple(kwargs.values())

    dependency_matrix = _compute_dependency_matrix(**kwargs)
    resolution_order = _compute_resolution_order(parameters, dependency_matrix)

    def _resolve_param_values(resolved: list[any], parameter: int) -> list:
        """Get possible values for a parameter given resolved dependencies."""
        argument = arguments[parameter]

        if callable(argument):
            dependencies = dependency_matrix[parameter]
            dependency_values = [resolved[dependency] for dependency in dependencies]

            try:
                result = argument(*dependency_values)
            except Exception as ex:
                raise ResolutionError(ex)

            # if constraint function returns a single value, wrap it in a list
            if not isinstance(result, list):
                return [result]

            return result

        if isinstance(argument, list):
            return argument

        return [argument]

    def _solve_recursive(resolved: list[any], resolution_index: int) -> Iterator[Tuple]:
        if resolution_index >= len(resolution_order):
            yield tuple(resolved)
            return

        parameter = resolution_order[resolution_index]
        arguments = _resolve_param_values(resolved, parameter)

        for argument in arguments:
            resolved[parameter] = argument
            yield from _solve_recursive(resolved, resolution_index + 1)

    # Initialize resolved list with None values
    resolved = [None] * len(parameters)
    return list(_solve_recursive(resolved, 0))


def build_param_id(parameters, value_tuple):
    """Readable pytest ID for one parameter tuple, e.g.
    `formats:Bfp4_b->Float16_b-mathop:Sin`.

    Exposed so tests that call pytest.mark.parametrize directly (because they build
    their own value tuples) can produce the same IDs as @parametrize, keeping -k
    filters on format and mathop working across the whole suite.
    """
    parts = []
    for param, value in zip(parameters, value_tuple):
        if isinstance(value, InputOutputFormat):
            # Name operand B only when it differs from A, so A == B ids keep their spelling
            # and an A != B row cannot collide with the A == B row of the same A.
            inputs = value.input_format.name
            if value.input_format_B != value.input_format:
                inputs += f"+{value.input_format_B.name}"
            param_value = f"{inputs}->{value.output_format.name}"
        elif hasattr(value, "name"):
            param_value = value.name
        elif hasattr(value, "value"):
            param_value = str(value.value)
        else:
            param_value = str(value)
        parts.append(f"{param}:{param_value}")
    return "-".join(parts)


def parametrize(**kwargs: any):
    compile_key_fn = None
    _rt_names = set()
    _combo_rt_indices = {}
    unwrapped = {}
    for name, value in kwargs.items():
        if isinstance(value, _RuntimeMarker):
            _rt_names.add(name)
            unwrapped[name] = value.value
        elif (
            isinstance(value, list)
            and value
            and all(isinstance(v, tuple) for v in value)
            and any(isinstance(el, _RuntimeMarker) for combo in value for el in combo)
        ):
            _combo_rt_indices[name] = frozenset(
                i
                for combo in value
                for i, el in enumerate(combo)
                if isinstance(el, _RuntimeMarker)
            )
            unwrapped[name] = [
                tuple(v.value if isinstance(v, _RuntimeMarker) else v for v in combo)
                for combo in value
            ]
        else:
            unwrapped[name] = value

    if _rt_names or _combo_rt_indices:

        def compile_key_fn(params):
            parts = []
            for k, v in sorted(params.items()):
                if k in _rt_names:
                    continue
                if k in _combo_rt_indices:
                    if len(v) == 1 and isinstance(v[0], tuple):
                        v = v[0]
                    rt_indices = _combo_rt_indices[k]
                    v = tuple(el for i, el in enumerate(v) if i not in rt_indices)
                parts.append((k, v))
            return tuple(parts)

    parameters = tuple(unwrapped.keys())
    parameters_string = ",".join(parameters)
    parameter_values = _params_solve_dependencies(**unwrapped)

    ids = [build_param_id(parameters, values) for values in parameter_values]

    runtime_axes = tuple(sorted(_rt_names)) + tuple(
        f"{name}[{index}]"
        for name, indices in sorted(_combo_rt_indices.items())
        for index in sorted(indices)
    )

    def decorator(test_function):
        if compile_key_fn is not None:
            test_function = getattr(pytest.mark, RUNTIME_AXES_MARK)(
                compile_key_fn=compile_key_fn, runtime_axes=runtime_axes
            )(test_function)
        return pytest.mark.parametrize(parameters_string, parameter_values, ids=ids)(
            test_function
        )

    return decorator


@deprecated("Try using parametrize or python inbuilt product function")
def generate_params(**kwargs: any) -> List[tuple]:
    wrap_list = lambda x: [x] if not isinstance(x, list) else x
    arguments = [wrap_list(value) for value in kwargs.values() if value is not None]

    return product(*arguments)


def input_output_formats(
    formats: List[DataFormat], same: bool = False
) -> List[InputOutputFormat]:
    """
    Generates a list of InputOutputFormat instances based on the given formats.
    This function is used to create input-output format combinations for testing.
    Parameters:
    formats (List[DataFormat]): A list of formats that are supported for this test.
    Returns:
    List[InputOutputFormat]: A list of InputOutputFormat instances representing the generated format combinations.
    """
    if same:
        return [InputOutputFormat(input, input) for input in formats]
    return [InputOutputFormat(input, output) for input in formats for output in formats]


def quasar_mx_smoke(
    input_format: DataFormat, output_format: DataFormat
) -> List[InputOutputFormat]:
    """
    Single MX format pair for a test that is not the pack or the unpack test.

    On Quasar the MX formats live only in L1. The unpacker decodes every one of them
    to Float16_b in SrcA/SrcB (@ref infer_unpack_out), so an op fed an MX input runs
    the exact same math and pack configuration as the Float16_b row beside it in the
    same sweep, and an op writing an MX output only exercises the packer. Sweeping MX
    across a whole test therefore re-measures one unpacker descriptor field against an
    unchanged pipeline. test_pack_quasar and test_unpack_unary_operand_quasar own
    those two conversions: MxFp4 / MxInt8 / MxInt4 / MxInt2 as a full cross product,
    and MxFp8R / MxFp8P as one directed pair each (unpack decodes MxFp8* to
    Float16_b, pack encodes Float16_b to MxFp8*). MxFp8 stays out of that cross
    product because those two suites are already the bulk of the Quasar compile.

    Every other test keeps exactly one pair, so the MX-conditional plumbing it does
    own stays covered: MX stimulus clamping and the sub-byte L1 tile-size constraints.

    MxFp4_2x_A / MxFp4_2x_B are not covered by this rule. They are real SrcA/SrcB
    register formats that change the math format and the per-tile MVMUL sequence, so
    they are swept wherever they apply (matmul, reduce GAPOOL).

    MxFp8P is the other exception, in the matmul, eltwise binary and reduce families
    only (@ref quasar_bfp8_analog). It is the Quasar porting analog of Bfp8_b, the
    operand format production models run these ops on, so those sweeps carry it as a
    regular row covering the same workload as the WH/BH Bfp8_b rows. The formats differ,
    so compare_test_and_perf.py does not pair the rows.

    Parameters:
    input_format (DataFormat): MX format to feed from L1, or the L1 input paired with
        an MX output when the test's MX coverage is on the pack side.
    output_format (DataFormat): the paired output format.
    Returns:
    List[InputOutputFormat]: a one-element list, ready to concatenate onto an
        input_output_formats() product.
    """
    return [InputOutputFormat(input_format, output_format)]


def quasar_bfp8_analog() -> List[InputOutputFormat]:
    """
    The MxFp8P -> Float16_b row of a Quasar matmul, eltwise binary or reduce sweep.

    Quasar has no Bfp8_b. MxFp8P is its porting analog, so this row stands in for the
    production Bfp8_b math rows and covers the same workload as the WH/BH Bfp8_b rows of
    the same op.
    It sits beside the @ref quasar_mx_smoke pair, not in place of it.

    Returns:
    List[InputOutputFormat]: a one-element list, ready to concatenate onto a format list.
    """
    return [InputOutputFormat(DataFormat.MxFp8P, DataFormat.Float16_b)]


def generate_combination(formats: List[Tuple[DataFormat]]) -> List[FormatConfig]:
    """
    A function that creates a list of FormatConfig objects from a list of DataFormat objects that client wants to test.
    This function is useful for creating a list of FormatConfig objects for testing multiple formats combinations
    and cases which the user has specifically defined and wants to particularly test instead of a full format flush.
    Args:
    formats (List[Tuple[DataFormat]]): A list of tuples of DataFormat objects for which FormatConfig objects need to be created.
    Returns:
    List[FormatConfig]: A list of FormatConfig objects created from the list of DataFormat objects passed as input.
    Example:
    >>> formats = [(DataFormat.Float16, DataFormat.Float32, DataFormat.Float16, DataFormat.Float32, DataFormat.Float32)]
    >>> format_configs = generate_combination(formats)
    >>> print(format_configs[0].unpack_A_src)
    DataFormat.Float16
    >>> print(format_configs[0].unpack_B_src)
    DataFormat.Float16
    """
    return [
        (
            FormatConfig(
                unpack_A_src=tuple[0],
                unpack_A_dst=tuple[1],
                pack_src=tuple[2],
                pack_dst=tuple[3],
                math=tuple[4],
            )
            if len(tuple) == 5
            else FormatConfig(
                unpack_A_src=tuple[0],
                unpack_A_dst=tuple[1],
                unpack_B_src=tuple[2],
                unpack_B_dst=tuple[3],
                pack_src=tuple[4],
                pack_dst=tuple[5],
                math=tuple[6],
                same_src_format=False,
            )
        )
        for tuple in formats
    ]


@dataclass(frozen=True)
class QuasarSfpuVariant:
    """One executable Quasar SFPU format and data-movement configuration."""

    formats: InputOutputFormat
    dest_acc: DestAccumulation
    unpack_to_dest: bool
    unpack_dst: DataFormat
    sfpu_src: DataFormat
    sfpu_dst: DataFormat
    pack_src: DataFormat

    @property
    def uses_fpu(self) -> bool:
        return not self.unpack_to_dest

    @property
    def unpacks_fp32_into_16bit_dest(self) -> bool:
        """fp32 unpacked straight into a 16-bit Dest: a legal pair that ttsim does not implement
        and no kernel outside the test harness takes."""
        return self.formats.input_format.is_32_bit() and not self.sfpu_src.is_32_bit()

    def apply_formats(self, formats_config: List[FormatConfig]) -> None:
        """Apply the resolved Dest-facing formats after generic inference."""
        for config in formats_config:
            config.unpack_A_dst = self.unpack_dst
            config.unpack_B_dst = self.unpack_dst
            config.unpack_S_dst = self.unpack_dst
            config.math = self.unpack_dst
            config.sfpu_src = self.sfpu_src
            config.sfpu_dst = self.sfpu_dst
            config.pack_src = self.pack_src
            config.pack_S_src = self.pack_src


def _quasar_narrow_dest_candidates(
    input_format: DataFormat, output_format: DataFormat
) -> Tuple[DataFormat, ...]:
    candidates = []
    for candidate in (
        _quasar_effective_sfpu_format(input_format),
        _quasar_effective_sfpu_format(output_format),
    ):
        if not candidate.is_32_bit() and candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def _make_quasar_sfpu_variant(
    formats: InputOutputFormat,
    dest_acc: DestAccumulation,
    *,
    unpack_to_dest: bool,
    unpack_dst: DataFormat,
    sfpu_src: DataFormat,
    sfpu_dst: DataFormat,
    pack_src: DataFormat,
) -> Optional[QuasarSfpuVariant]:
    if not is_valid_quasar_packer_conversion(pack_src, formats.output_format):
        return None
    return QuasarSfpuVariant(
        formats=formats,
        dest_acc=dest_acc,
        unpack_to_dest=unpack_to_dest,
        unpack_dst=unpack_dst,
        sfpu_src=sfpu_src,
        sfpu_dst=sfpu_dst,
        pack_src=pack_src,
    )


def _resolve_quasar_typecast_variant(
    formats: InputOutputFormat, dest_acc: DestAccumulation
) -> Optional[QuasarSfpuVariant]:
    input_format = formats.input_format
    output_format = formats.output_format
    requires_32bit_dest = input_format.is_32_bit() or output_format.is_32_bit()
    # A UInt8 pair with a Float16_b or UInt16 endpoint also runs in a 32-bit Dest, like
    # tt-metal's preserve_fp32_precision typecast.
    allows_32bit_dest = requires_32bit_dest or (
        DataFormat.UInt8 in (input_format, output_format)
        and {input_format, output_format}
        <= {DataFormat.UInt8, DataFormat.Float16_b, DataFormat.UInt16}
    )

    if dest_acc == DestAccumulation.Yes and not allows_32bit_dest:
        return None
    if dest_acc == DestAccumulation.No and requires_32bit_dest:
        return None

    if (
        output_format in (DataFormat.Int8, DataFormat.UInt8)
        and dest_acc == DestAccumulation.Yes
    ):
        # The SFPU leaves an 8-bit result as a whole word in a 32-bit Dest, and the packer narrows it.
        # Same rule as tt-metal's get_single_pack_src_format (#67232, #67811).
        pack_src = DataFormat.Int32
    elif output_format.is_integer():
        pack_src = quasar_sfpu_hardware_format(output_format)
    elif dest_acc == DestAccumulation.Yes:
        pack_src = DataFormat.Float32
    else:
        pack_src = output_format

    # A bf16 operand never unpacks straight to a 32-bit Dest in a real kernel
    # (operand_fits_unpack_to_dest): copy_tile stages it through SrcA plus a datacopy, which widens
    # it to fp32. Stage it the same way, so the SFPU reads the fp32 Dest it reads in tt-metal.
    if input_format == DataFormat.Float16_b and dest_acc == DestAccumulation.Yes:
        fpu_source = _quasar_fpu_source_format(input_format)
        if not is_valid_quasar_fpu_path(
            input_format, fpu_source, DataFormat.Float32, dest_acc
        ):
            return None
        return _make_quasar_sfpu_variant(
            formats,
            dest_acc,
            unpack_to_dest=False,
            unpack_dst=fpu_source,
            sfpu_src=input_format,
            sfpu_dst=output_format,
            pack_src=pack_src,
        )

    unpack_dst_format = _quasar_effective_sfpu_format(input_format)
    if not is_valid_quasar_unpack_to_dest(
        input_format,
        unpack_dst_format,
        dest_acc,
        allow_narrow_in_32bit_dest=True,
    ):
        return None

    # SFPU consumes the narrow input representation and overwrites Dest with
    # the converted output, so widening before SFPU is not required.
    return _make_quasar_sfpu_variant(
        formats,
        dest_acc,
        unpack_to_dest=True,
        unpack_dst=unpack_dst_format,
        sfpu_src=input_format,
        sfpu_dst=output_format,
        pack_src=pack_src,
    )


def _resolve_quasar_direct_sfpu_variant(
    formats: InputOutputFormat, dest_acc: DestAccumulation, dest_format: DataFormat
) -> Optional[QuasarSfpuVariant]:
    if not is_valid_quasar_unpack_to_dest(formats.input_format, dest_format, dest_acc):
        return None

    sfpu_format = (
        DataFormat.UInt16
        if formats.input_format == DataFormat.UInt16 and dest_format == DataFormat.Int16
        else dest_format
    )
    return _make_quasar_sfpu_variant(
        formats,
        dest_acc,
        unpack_to_dest=True,
        unpack_dst=dest_format,
        sfpu_src=sfpu_format,
        sfpu_dst=sfpu_format,
        pack_src=dest_format,
    )


def _resolve_quasar_fpu_sfpu_variant(
    formats: InputOutputFormat, dest_acc: DestAccumulation, dest_format: DataFormat
) -> Optional[QuasarSfpuVariant]:
    fpu_source = _quasar_fpu_source_format(formats.input_format)
    if not is_valid_quasar_fpu_path(
        formats.input_format, fpu_source, dest_format, dest_acc
    ):
        return None

    return _make_quasar_sfpu_variant(
        formats,
        dest_acc,
        unpack_to_dest=False,
        unpack_dst=fpu_source,
        sfpu_src=dest_format,
        sfpu_dst=dest_format,
        pack_src=dest_format,
    )


def _quasar_dest_candidates(
    formats: InputOutputFormat, dest_acc: DestAccumulation
) -> Tuple[DataFormat, ...]:
    if dest_acc == DestAccumulation.No:
        return _quasar_narrow_dest_candidates(
            formats.input_format, formats.output_format
        )
    wide = DataFormat.Int32 if formats.input_format.is_integer() else DataFormat.Float32
    return (wide,)


def resolve_quasar_sfpu_variant(
    op: Optional[MathOperation],
    formats: InputOutputFormat,
    dest_acc: DestAccumulation,
    *,
    unpack_to_dest: Optional[bool] = None,
) -> Optional[QuasarSfpuVariant]:
    """Resolve one exact requested external format and Dest configuration.

    ``unpack_to_dest`` pins the route: None prefers Unpack-to-Dest and falls back to the FPU
    datacopy, True and False take only that route (None when it is not valid).
    """
    if op == MathOperation.Typecast:
        variant = _resolve_quasar_typecast_variant(formats, dest_acc)
        if variant is None or unpack_to_dest is None:
            return variant
        # Typecast has one route per format pair; honour the pin by rejecting the other one.
        return variant if variant.unpack_to_dest == unpack_to_dest else None

    # Only SFPU typecast may cross the integer/float boundary.
    if formats.input_format.is_integer() != formats.output_format.is_integer():
        return None

    for dest_format in _quasar_dest_candidates(formats, dest_acc):
        if unpack_to_dest is not False:
            variant = _resolve_quasar_direct_sfpu_variant(
                formats, dest_acc, dest_format
            )
            if variant is not None:
                return variant
        if unpack_to_dest is not True:
            variant = _resolve_quasar_fpu_sfpu_variant(formats, dest_acc, dest_format)
            if variant is not None:
                return variant
    return None


def _quasar_sfpu_state_key(variant: QuasarSfpuVariant) -> Tuple:
    return (
        variant.dest_acc,
        variant.sfpu_src,
        variant.sfpu_dst,
        variant.pack_src,
    )


def _deduplicate_quasar_sfpu_operation_variants(
    variants: List[QuasarSfpuVariant],
) -> List[QuasarSfpuVariant]:
    representatives = {}
    for variant in variants:
        key = _quasar_sfpu_state_key(variant)
        current = representatives.get(key)

        # Keep one route per state. Prefer direct Unpack-to-Dest, then prefer a
        # route with no L1-to-Dest or Dest-to-L1 format conversion.
        variant_is_identity = (
            variant.formats.input_format == variant.unpack_dst
            and variant.pack_src == variant.formats.output_format
        )
        current_is_identity = current is not None and (
            current.formats.input_format == current.unpack_dst
            and current.pack_src == current.formats.output_format
        )
        if (
            current is None
            or (variant.unpack_to_dest and not current.unpack_to_dest)
            or (
                variant.unpack_to_dest == current.unpack_to_dest
                and variant_is_identity
                and not current_is_identity
            )
        ):
            representatives[key] = variant

    return list(representatives.values())


def generate_quasar_sfpu_format_variants(
    op: Optional[MathOperation],
    formats_list: List[InputOutputFormat],
    *,
    full_format_route_sweep: bool = False,
    fpu_route_input_formats: Tuple[DataFormat, ...] = (),
) -> List[QuasarSfpuVariant]:
    """Generate executable Quasar SFPU variants.

    By default, keep one variant for each format combination seen by SFPU and
    the packer. Set ``full_format_route_sweep=True`` to keep every valid
    Unpack-to-Dest and FPU-to-Dest path. Typecast keeps each input/output
    conversion.

    Args:
        full_format_route_sweep: Include every valid input/output format
            conversion and data path (Unpack-to-Dest or FPU-to-Dest). When
            false, keep only one representative for each format seen by SFPU.
        fpu_route_input_formats: Input formats that also keep the FPU datacopy
            route where Unpack-to-Dest is the preferred one, as a separate
            variant after it (``unpack_to_dest=False``). A real kernel stages
            such an operand through SrcA when an FPU op feeds the SFPU.
            Needs ``full_format_route_sweep``: the deduplication would drop it.
    """
    assert (
        full_format_route_sweep or not fpu_route_input_formats
    ), "fpu_route_input_formats needs full_format_route_sweep=True"
    variants = []
    for formats in formats_list:
        for dest_acc in (DestAccumulation.No, DestAccumulation.Yes):
            variant = resolve_quasar_sfpu_variant(op, formats, dest_acc)
            if variant is None:
                continue
            variants.append(variant)
            if (
                variant.unpack_to_dest
                and formats.input_format in fpu_route_input_formats
            ):
                fpu_variant = resolve_quasar_sfpu_variant(
                    op, formats, dest_acc, unpack_to_dest=False
                )
                if fpu_variant is not None:
                    variants.append(fpu_variant)

    if full_format_route_sweep:
        return variants

    # Remove variants that present the same Dest and pack-source formats to SFPU.
    # For example, with DestAccumulation.Yes, Float32 -> Float16 through
    # Unpack-to-Dest duplicates Float16 -> Float16 through FPU widening: both
    # run SFPU on Float32 in Dest and pack from Float32 to Float16.
    return _deduplicate_quasar_sfpu_operation_variants(variants)


def unique_quasar_sfpu_formats(
    variants: List[QuasarSfpuVariant],
) -> List[InputOutputFormat]:
    """Return each external input/output format pair once, preserving order."""
    formats = []
    seen = set()
    for variant in variants:
        key = (variant.formats.input_format, variant.formats.output_format)
        if key not in seen:
            seen.add(key)
            formats.append(variant.formats)
    return formats


def quasar_sfpu_dest_acc_modes(
    variants: List[QuasarSfpuVariant], formats: InputOutputFormat
) -> List[DestAccumulation]:
    """Return the Dest modes retained by a deduplicated variant list for *formats*."""
    dest_acc_modes = []
    for variant in variants:
        if variant.formats == formats and variant.dest_acc not in dest_acc_modes:
            dest_acc_modes.append(variant.dest_acc)
    return dest_acc_modes


QUASAR_SFPU_VARIANT_AXES = ("formats", "dest_acc", "unpack_to_dest")


def quasar_sfpu_variant_fields(variant: QuasarSfpuVariant) -> Tuple:
    """The values of QUASAR_SFPU_VARIANT_AXES that name *variant* in a test ID."""
    return (variant.formats, variant.dest_acc, variant.unpack_to_dest)


def select_quasar_sfpu_variant(
    variants: List[QuasarSfpuVariant],
    formats: InputOutputFormat,
    dest_acc: DestAccumulation,
    unpack_to_dest: bool,
) -> QuasarSfpuVariant:
    """The one variant of *variants* that the formats / dest_acc / unpack_to_dest axes name."""
    fields = (formats, dest_acc, unpack_to_dest)
    matches = []
    for variant in variants:
        if quasar_sfpu_variant_fields(variant) == fields and variant not in matches:
            matches.append(variant)
    assert len(matches) == 1, f"{len(matches)} Quasar SFPU variants match {fields}"
    return matches[0]


def quasar_sfpu_variant_axes(variants) -> dict:
    """Split QuasarSfpuVariant values into flat formats / dest_acc / unpack_to_dest axes.

    Splat the result into ``parametrize`` so each field gets its own harness name and test ID
    part, as on Wormhole/Blackhole, and map the three values back with
    select_quasar_sfpu_variant. *variants* is a list, or a callable over earlier axes (by
    parameter name) that returns one. The cases are the same as one axis over the variants;
    a variant the three fields do not tell apart fails collection.
    """
    source = variants if callable(variants) else (lambda: variants)
    dependencies = tuple(inspect.signature(source).parameters)
    last = len(QUASAR_SFPU_VARIANT_AXES) - 1

    def make_axis(index: int):
        def axis(*args):
            dependency_values = args[: len(dependencies)]
            prefix = tuple(args[len(dependencies) :])
            candidates = source(*dependency_values)
            values = []
            for variant in candidates:
                fields = quasar_sfpu_variant_fields(variant)
                if fields[:index] == prefix and fields[index] not in values:
                    values.append(fields[index])
            if index == last:
                for value in values:
                    select_quasar_sfpu_variant(candidates, *prefix, value)
            return values

        axis.__signature__ = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in dependencies + QUASAR_SFPU_VARIANT_AXES[:index]
            ]
        )
        return axis

    return {name: make_axis(i) for i, name in enumerate(QUASAR_SFPU_VARIANT_AXES)}


def generate_quasar_srcs_format_dest_acc_combinations(
    formats_list: List[InputOutputFormat],
) -> List[Tuple[InputOutputFormat, DestAccumulation]]:
    """UNP_S -> SrcS -> PACK1 combinations.

    16-bit inputs stay 16-bit in SrcS (no fp16 -> TF32 conversion), so
    16-bit-input -> 32-bit-output is dropped.
    """
    combinations: List[Tuple[InputOutputFormat, DestAccumulation]] = []

    for fmt in formats_list:
        in_fmt = fmt.input_format

        if not in_fmt.is_32_bit() and fmt.output_format.is_32_bit():
            continue

        if in_fmt.is_32_bit():
            dest_acc_modes = (DestAccumulation.Yes,)
        elif in_fmt.is_mx_format():
            dest_acc_modes = (DestAccumulation.No,)
        else:
            dest_acc_modes = (DestAccumulation.No, DestAccumulation.Yes)

        for dest_acc in dest_acc_modes:
            combinations.append((fmt, dest_acc))

    return combinations


def calculate_edgecase_dest_indices(
    dest_acc: bool, result_tiles: int, dest_sync_modes: List[DestSync] = [DestSync.Half]
):
    """
    Generate the lowest and highest possible dest index depending on the DestSync mode and whether dest is 32bit or not.

    Key rules:
    1. The lowest possible dest index is always 0.
    2. When DestSync.Half:  max_dst_tiles=8 (if dest is 16bit) or max_dst_tiles=4 (if dest is 32bit)
    3. When DestSync.Full:  max_dst_tiles=16 (if dest is 16bit) or max_dst_tiles=8 (if dest is 32bit)
    4. A result that does not fit in dest is processed one full section at a time, which
       leaves no room for an offset, so 0 is the only index.

    Args:
        dest_acc: Dest 16/32 bit mode, has to match is_fp32_dest_acc_en from C++
        result_tiles: Number of tiles in the result matrix
        dest_sync_modes: List of DestSync modes to generate indices for. If None, uses [DestSync.Half]

    Returns:
        List of tuples: (dest_sync, dst_index)
    """

    combinations = []

    for dest_sync in dest_sync_modes:
        # get_max_dst_index clamps dest_index to 0 when result_tiles > dest capacity
        max_index = get_max_dst_index(dest_sync, dest_acc, result_tiles)

        # Add both combinations: lowest possible index = 0 and at max possible index
        # If max_index = 0 add only (dest_sync, 0) to avoid duplicates
        combinations.extend([(dest_sync, 0)])
        if max_index != 0:
            combinations.extend([(dest_sync, max_index)])

    return combinations


def get_max_dst_index(dest_sync: DestSync, dest_acc: bool, result_tiles: int) -> int:
    return max(max_dest_tiles(dest_acc, dest_sync) - result_tiles, 0)


def generate_unary_input_dimensions(dest_acc, dest_sync=DestSync.Half, tile_shape=None):
    """Generate all possible input dimensions for unary operations.
    These dimensions are determined by the number of tiles that can fit into dest, which is determined by dest_sync and dest_acc.
    The generated input dimensions should ensure that all of the data fits into dest without any overflow when running unary operations.

    Key rules:
    1. When DestSync.Half:  max_tiles_in_dest=8 (if dest is 16bit) or max_tiles_in_dest=4 (if dest is 32bit)
    2. When DestSync.Full:  max_tiles_in_dest=16 (if dest is 16bit) or max_tiles_in_dest=8 (if dest is 32bit)

    Args:
        dest_acc: Dest 16/32 bit mode
        dest_sync: DestSync mode. Defaults to DestSync.Half

    Returns:
        List of input dimensions
    """

    max_tiles_in_dest = max_dest_tiles(dest_acc, dest_sync)

    if tile_shape is None:
        tile_shape = construct_tile_shape()

    num_tile_rows = tile_shape.total_row_dim()
    num_tile_cols = tile_shape.total_col_dim()

    return [
        [row * num_tile_rows, column * num_tile_cols]
        for row in range(1, max_tiles_in_dest + 1)
        for column in range(1, (max_tiles_in_dest // row) + 1)
    ]


def generate_reduced_input_dimensions(
    dest_acc, dest_sync=DestSync.Half, tile_shape=None
):
    """Minimal set of input dimensions that cover every distinct dest layout.
    Returns shapes: a single tile, a full-width row, a full-height column,
    a balanced grid, an odd tile number example (max_tiles_in_dest - 1), and a multi-section
    matrix that overflows dest and forces bank switching (three sections:
    bank 0 → 1 → 0).

    Args:
        dest_acc: Dest 16/32 bit mode
        dest_sync: DestSync mode. Defaults to DestSync.Half
        tile_shape: Tile shape the dimensions are expressed in. Defaults to 32x32.

    Returns:
        List of representative input dimensions
    """

    # Three sections walk bank 0 -> bank 1 -> bank 0 under DestSync.Half, so the
    # wrap back to the first bank is covered and not just the initial switch.
    num_dest_sections = 3

    max_tiles_in_dest = max_dest_tiles(dest_acc, dest_sync)

    if tile_shape is None:
        tile_shape = construct_tile_shape()

    num_tile_rows = tile_shape.total_row_dim()
    num_tile_cols = tile_shape.total_col_dim()

    tile_counts = [
        (1, 1),
        (1, max_tiles_in_dest),
        (max_tiles_in_dest, 1),
        (2, max_tiles_in_dest // 2),
        (max_tiles_in_dest - 1, 1),
        (num_dest_sections * max_tiles_in_dest, 1),
    ]

    return [
        [rows * num_tile_rows, columns * num_tile_cols] for rows, columns in tile_counts
    ]


# Input sizes the WH/BH and Quasar datacopy sweeps both run, so their rows pair.
DATACOPY_SHARED_INPUT_DIMENSIONS = [[64, 64], [32, 256], [128, 256]]


# Dest sections a dest-depth sweep refills: 4 and 8 blocks walk both Half-sync banks several times.
DEST_DEPTH_BLOCK_COUNTS = (4, 8)


def generate_dest_depth_input_dimensions(
    dest_acc,
    dest_sync=DestSync.Half,
    tile_shape=None,
    block_counts=DEST_DEPTH_BLOCK_COUNTS,
):
    """Tall matrices that fill one Dest section per block, ``block_counts`` blocks each.

    Args:
        dest_acc: Dest 16/32 bit mode
        dest_sync: DestSync mode. Defaults to DestSync.Half
        tile_shape: Tile shape the dimensions are expressed in. Defaults to 32x32.
        block_counts: Number of full Dest sections each matrix spans.

    Returns:
        List of input dimensions, one per block count
    """
    if tile_shape is None:
        tile_shape = construct_tile_shape()

    max_tiles_in_dest = max_dest_tiles(dest_acc, dest_sync)
    return [
        [
            blocks * max_tiles_in_dest * tile_shape.total_row_dim(),
            tile_shape.total_col_dim(),
        ]
        for blocks in block_counts
    ]


def generate_parallel_matmul_dest_depth_profiles(dest_acc, dest_sync=DestSync.Half):
    """(SFPU operand, matmul A, matmul B) dims for the SFPU-parallel-matmul dest-depth sweeps.

    The matmul output (ct=2, kt=1) spans 4 and 8 full Dest sections beside an 8-tile SFPU operand.
    """
    rt_per_block = max_dest_tiles(dest_acc, dest_sync) // 2
    return [
        ([32, 256], [32 * blocks * rt_per_block, 32], [32, 64])
        for blocks in DEST_DEPTH_BLOCK_COUNTS
    ]


def quasar_sfpu_fpu_route_variants(
    formats_list: List[InputOutputFormat],
) -> List[QuasarSfpuVariant]:
    """FPU-datacopy routes into a 16-bit and a 32-bit Dest for the formats SrcA holds unconverted.

    The resolver prefers Unpack-to-Dest wherever it is valid, so it never picks these routes itself.
    """
    variants = []
    for formats in formats_list:
        if _quasar_fpu_source_format(formats.input_format) != formats.input_format:
            continue
        for dest_acc in (DestAccumulation.No, DestAccumulation.Yes):
            for dest_format in _quasar_dest_candidates(formats, dest_acc):
                variant = _resolve_quasar_fpu_sfpu_variant(
                    formats, dest_acc, dest_format
                )
                if variant is not None:
                    variants.append(variant)
                    break
    return variants


PERF_INPUT_DIMENSIONS = (
    [256, 32],
    [32, 256],
    [512, 32],
    [32, 512],
)

# One representative per HW tile MOP class, plus (2, 32) because production Quasar
# models run 2 x 32 tiles. Intersect with each test's functional
# tile-size set via ``select_perf_tile_sizes`` instead of pinning a single shape.
PERF_TILE_SIZES = (
    (32, 32),  # 4-face standard
    (16, 16),  # 1-face
    (32, 16),  # 2-face narrow
    (1, 32),  # tiny-tile MOP (shared with 4/8 x 32)
    (2, 32),  # tiny-tile MOP, model shape
)


def select_perf_tile_sizes(functional_tile_sizes):
    """Select MOP-class tile sizes that a functional sweep actually supports.

    Keeps ``PERF_TILE_SIZES`` order. MX / unpack-to-dest filters still apply at
    the call site; this only intersects with the functional tile-size list.
    """
    supported_tile_sizes = {tuple(tile_dims) for tile_dims in functional_tile_sizes}
    return [
        tile_dims for tile_dims in PERF_TILE_SIZES if tile_dims in supported_tile_sizes
    ]


def select_perf_input_dimensions(functional_dimensions, *, use_largest_fallback=True):
    """Select perf matrices from the dimensions supported by a functional test.

    Keep supported target matrices in ``PERF_INPUT_DIMENSIONS`` order. If the
    functional test supports none of them, optionally keep only its largest
    matrix. Prefer the taller matrix when multiple supported matrices have the
    same area.
    """
    normalized_dimensions = [list(dimensions) for dimensions in functional_dimensions]
    supported_dimensions = {tuple(dimensions) for dimensions in normalized_dimensions}
    selected_dimensions = [
        dimensions.copy()
        for dimensions in PERF_INPUT_DIMENSIONS
        if tuple(dimensions) in supported_dimensions
    ]
    if selected_dimensions:
        return selected_dimensions
    if not normalized_dimensions or not use_largest_fallback:
        return []

    return [
        max(
            normalized_dimensions,
            key=lambda dimensions: (
                dimensions[0] * dimensions[1],
                dimensions[0],
            ),
        )
    ]


def generate_perf_input_dimensions(
    dest_acc,
    dest_sync=DestSync.Half,
    tile_shape=None,
    *,
    use_largest_fallback=True,
):
    """Dest-full tall and wide matrices, scaled by ``tile_shape``.

    Tile counts are ``(max_tiles, 1)`` and ``(1, max_tiles)`` for the dest
    capacity of ``dest_sync`` / ``dest_acc``. ``use_largest_fallback`` is kept
    for call-site compatibility; dest-fill matrices always fit dest.
    """
    if tile_shape is None:
        tile_shape = construct_tile_shape()

    max_tiles_in_dest = max_dest_tiles(dest_acc, dest_sync)
    tile_rows = tile_shape.total_row_dim()
    tile_cols = tile_shape.total_col_dim()

    dest_fill_tile_counts = ((max_tiles_in_dest, 1), (1, max_tiles_in_dest))
    dimensions = []
    seen = set()
    for rt_dim, ct_dim in dest_fill_tile_counts:
        matrix = [rt_dim * tile_rows, ct_dim * tile_cols]
        key = tuple(matrix)
        if key not in seen:
            seen.add(key)
            dimensions.append(matrix)

    if dimensions or not use_largest_fallback:
        return dimensions

    return select_perf_input_dimensions(
        generate_unary_input_dimensions(
            dest_acc, dest_sync=dest_sync, tile_shape=tile_shape
        ),
        use_largest_fallback=True,
    )


def get_num_blocks_and_num_tiles_in_block(
    dest_sync: DestSync,
    dest_acc: DestAccumulation,
    formats: InputOutputFormat,
    input_dimensions: List[int],
    tile_dimensions: List[int] = None,
    blocks_algorithm: BlocksCalculationAlgorithm = BlocksCalculationAlgorithm.Standard,
) -> Tuple[int, int]:
    """
    Calculate the number of blocks and tiles per block needed to process an input matrix.

    This function partitions an input matrix into blocks, where each block contains the maximum
    number of tiles that can fit into the destination register given the constraints of dest_sync
    mode, accumulation mode, and data formats.

    Args:
        dest_sync: Destination synchronization mode (Half or Full) that determines register capacity.
        dest_acc: Destination datum width extension mode. (16-bit or 32-bit) affecting available space.
        formats: Input and output data formats, which impact destination register capacity
        input_dimensions: Input matrix dimensions in elements [rows, cols]
        tile_dimensions: Tile dimensions in elements [rows, cols]. Defaults to [32, 32]
        blocks_algorithm: Algorithm for block calculation. Standard uses total tiles,
                         while other algorithms (e.g., for untilize/tilize) may use only one tile-row

    Returns:
        Tuple of (num_blocks, num_tiles_in_block):
            - num_blocks: Number of blocks needed to process the entire input
            - num_tiles_in_block: Number of tiles in each block
    Note:
        It is suggested to create tests with input dimensions such that all data can be
        processed with blocks of the same size. Opposite is possible but not recommended.
    """

    if tile_dimensions is None:
        tile_dimensions = TILE_DIMENSIONS

    num_rows_tensor, num_cols_tensor = input_dimensions
    num_rows_tile, num_cols_tile = tile_dimensions

    # The Dest the kernel will actually run with: TestConfig promotes an outlier
    # combination to a 32-bit Dest, which halves the tile capacity just as a requested
    # dest_acc=Yes does.
    dest_acc = effective_dest_acc(formats.input_format, formats.output_format, dest_acc)

    max_tiles_in_dest = max_dest_tiles(
        dest_acc == DestAccumulation.Yes or formats.input_format.is_32_bit(), dest_sync
    )

    # Here we make an assumption that dense tiling is used,
    # meaning that the input matrix is fully covered by tiles without any padding or partial tiles.
    num_tiles_in_input = (num_rows_tensor // num_rows_tile) * (
        num_cols_tensor // num_cols_tile
    )

    # For untilize and tilize we use only one tile-row for calculating block parameters.
    # This is because untilize and tilize only operate on one tile-row at a time,
    # so the number of tiles in a block is determined by how many tiles can fit in one tile-row of the input matrix,
    # rather than the total number of tiles in the input matrix.
    num_tiles_for_calculation = (
        num_tiles_in_input
        if blocks_algorithm == BlocksCalculationAlgorithm.Standard
        or blocks_algorithm == BlocksCalculationAlgorithm.Tilize
        else num_tiles_in_input // (num_rows_tensor // num_rows_tile)
    )

    # Our LLK api contract is bounded to always iterate over blocks of same size.
    # It is possible to use blocks of different sizes, but it's not recommended.
    if (
        num_tiles_for_calculation > max_tiles_in_dest
        and num_tiles_for_calculation % max_tiles_in_dest != 0
    ):
        raise ValueError(
            f"Input dimensions {input_dimensions} with tile size {tile_dimensions} "
            f"and {blocks_algorithm.name} block calculation algorithm result in {num_tiles_in_input} tiles, "
            f"which cannot be evenly divided into blocks of size {max_tiles_in_dest} tiles."
        )

    num_blocks = math.ceil(num_tiles_for_calculation / max_tiles_in_dest)

    num_tiles_in_block = math.ceil(num_tiles_for_calculation / num_blocks)

    return num_blocks, num_tiles_in_block
