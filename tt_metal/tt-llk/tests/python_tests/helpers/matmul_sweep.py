# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Helper functions for dimension-related calculations in matrix operations and Matmul test configurations for matmul test sweeping.
"""
from dataclasses import dataclass
from typing import Iterable, List, NamedTuple, Tuple

from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    StochasticRounding,
    Transpose,
)
from helpers.param_config import get_max_dst_index, max_dest_tiles


# =========================
# Configuration Classes
# =========================
@dataclass
class TileDimensions:
    in0_dimensions: Tuple[int, int]
    in1_dimensions: Tuple[int, int]
    output_dimensions: Tuple[int, int]
    rt_dim: int
    ct_dim: int
    kt_dim: int
    tile_cnt: int
    tile_cnt_in0: int
    tile_cnt_in1: int
    output_tile_cnt: int
    in0_tile_r_dim: int
    in0_tile_c_dim: int
    in1_tile_r_dim: int
    in1_tile_c_dim: int


@dataclass
class FaceLayoutConfig:
    unpack_transpose_faces: Transpose
    unpack_transpose_within_face: Transpose
    num_faces_in0: int
    num_faces_in1: int
    num_faces: int
    # partial_face_in0/in1/math become PARTIAL_FACE_A/B/MATH, which no C++ source reads (the matmul
    # LLK derives partial faces from the tile shapes). Perf-schema-only: kept for the perf_math_matmul
    # partial_a/partial_b/partial_face_math columns.
    partial_face_in0: bool
    partial_face_in1: bool
    partial_face_math: bool
    partial_face_pack: bool


class FaceLayoutParameters(NamedTuple):
    """Parameters for face layout configuration."""

    transpose_faces: Transpose
    transpose_within: Transpose
    partial_face: bool


@dataclass
class MatmulConfig:
    tile_dimensions: TileDimensions
    face_layout_config: FaceLayoutConfig
    formats: FormatConfig
    stochastic_rnd: StochasticRounding
    dst_index: int
    dest_sync: DestSync
    dest_acc: DestAccumulation


# Axis names a MatmulConfig is split into for ``parametrize``; ``input_tile_dimensions`` is
# ((in0 rows, in0 cols), (in1 rows, in1 cols)) of one tile.
MATMUL_CONFIG_AXES = (
    "formats",
    "dest_acc",
    "dest_sync",
    "stochastic_rnd",
    "dst_index",
    "input_tile_dimensions",
    "ct_dim",
    "rt_dim",
    "kt_dim",
    "unpack_transpose_faces",
)


def matmul_config_columns(config: MatmulConfig) -> tuple:
    """The ``MATMUL_CONFIG_AXES`` values of ``config``."""
    tile = config.tile_dimensions
    return (
        config.formats,
        config.dest_acc,
        config.dest_sync,
        config.stochastic_rnd,
        config.dst_index,
        (
            (tile.in0_tile_r_dim, tile.in0_tile_c_dim),
            (tile.in1_tile_r_dim, tile.in1_tile_c_dim),
        ),
        tile.ct_dim,
        tile.rt_dim,
        tile.kt_dim,
        config.face_layout_config.unpack_transpose_faces,
    )


def matmul_config_from_axes(
    formats,
    dest_acc,
    dest_sync,
    stochastic_rnd,
    dst_index,
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    unpack_transpose_faces,
) -> MatmulConfig:
    """Rebuild the MatmulConfig that ``matmul_config_columns`` split."""
    (in0_tile_r_dim, _), (_, in1_tile_c_dim) = input_tile_dimensions
    # Tiny tiles take the full-tile in0 and a tuple in1 shape, as sweep_tiny_tiles_matmul builds them.
    is_tiny = in0_tile_r_dim != TILE_DIM
    in1_dimensions = (kt_dim * TILE_DIM, ct_dim * TILE_DIM)
    tile_dimensions = generate_tile_dims(
        (
            [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
            in1_dimensions if is_tiny else list(in1_dimensions),
        ),
        in0_tile_r_dim=in0_tile_r_dim,
        in1_tile_c_dim=in1_tile_c_dim,
    )
    if not is_tiny:
        face_layout_config = FaceLayoutConfig(
            unpack_transpose_faces=unpack_transpose_faces,
            unpack_transpose_within_face=unpack_transpose_faces,
            num_faces_in0=4,
            num_faces_in1=4,
            num_faces=calculate_matmul_output_faces(4, 4),
            partial_face_in0=False,
            partial_face_in1=False,
            partial_face_math=False,
            partial_face_pack=False,
        )
    else:
        face_layout_config = FaceLayoutConfig(
            unpack_transpose_faces=unpack_transpose_faces,
            unpack_transpose_within_face=unpack_transpose_faces,
            num_faces_in0=2,
            num_faces_in1=4,
            num_faces=calculate_matmul_output_faces(2, 4),
            partial_face_in0=True,
            partial_face_in1=False,
            partial_face_math=in0_tile_r_dim < 16,
            partial_face_pack=True,
        )
    return MatmulConfig(
        tile_dimensions=tile_dimensions,
        face_layout_config=face_layout_config,
        formats=formats,
        stochastic_rnd=stochastic_rnd,
        dst_index=dst_index,
        dest_sync=dest_sync,
        dest_acc=dest_acc,
    )


# Keep in sync with tests/helpers/include/perf.h (PERF_ADDRESS wrap).
PERF_RING_TILES = 16

# Dest occupancy (rt, ct) through dest Half 16-bit (8 tiles): 1×N, 2×N, 4×1 / 4×2.
# Filtered by dest capacity. Dest-fill vectors/square and mid-fill stay separate.
DEST_RT_CT_BLOCKS = (
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 7),
    (1, 8),
    (2, 1),
    (2, 2),
    (2, 3),
    (2, 4),
    (4, 1),
    (4, 2),
)

# Odd t_dim (rt, ct >= 3 with min(rt, ct) odd): 16-tile dest blocks the sweeps above never reach.
ODD_REUSE_RT_CT = ((3, 3), (3, 4), (4, 3), (3, 5), (5, 3))
ODD_REUSE_KT_DIMS = (1, 2)


def mid_fill_rt_ct_pairs(max_tiles: int) -> List[tuple]:
    """Half-dest occupancy: 2×2, 1×(cap/2), (cap/2)×1 when they fit."""
    half = max_tiles // 2
    pairs = ((2, 2), (1, half), (half, 1))
    return [
        (rt, ct) for rt, ct in pairs if rt >= 1 and ct >= 1 and rt * ct <= max_tiles
    ]


def dest_corner_mn(max_tiles: int) -> List[tuple]:
    """(rt, ct): 1×1, dest-fill vectors/square, dest occupancy blocks, and half-dest mid-fill when they fit."""
    square = int(max_tiles**0.5)
    corners = [(1, 1), (1, max_tiles), (max_tiles, 1), (square, square)]
    corners.extend((rt, ct) for rt, ct in DEST_RT_CT_BLOCKS if rt * ct <= max_tiles)
    corners.extend(mid_fill_rt_ct_pairs(max_tiles))
    return list(dict.fromkeys(corners))


def unpack_matmul_fits_perf_ring(
    rt_dim: int, ct_dim: int, kt_dim: int, ring_tiles: int = PERF_RING_TILES
) -> bool:
    """True when one `_llk_unpack_AB_matmul_` from index 0 stays in the perf ring.

    PERF_ADDRESS only wraps the caller-programmed base. The unpack MOP then
    strides THCON: A by `kt_dim` for each extra output row, B by 1 for each
    extra output column. Last A index is `(rt-1)*kt`; last B index is `ct-1`.
    1×N keeps long-K (A does not stride); N×1 drops K that would walk A off
    the ring (and through PERF_INPUT_B / past L1).
    """
    last_a = (rt_dim - 1) * kt_dim
    last_b = ct_dim - 1
    return last_a < ring_tiles and last_b < ring_tiles


# ======================================================================
# Helper Functions: Defining the Tile & Face Layout Dimensions for Matmul
# ======================================================================


def get_face_dimensions(num_faces: int, is_horizontal: bool = True) -> Tuple[int, int]:
    """
    Get the (rows, cols) dimensions for a given face configuration.

    Face layouts in a 32×32 tile:
    - f0: rows 0-15, cols 0-15  (top-left)
    - f1: rows 0-15, cols 16-31 (top-right)
    - f2: rows 16-31, cols 0-15 (bottom-left)
    - f3: rows 16-31, cols 16-31 (bottom-right)

    Args:
        num_faces: Number of faces (1, 2, or 4)
        is_horizontal: For 2-face mode, True = f0,f1 (horizontal), False = f0,f2 (vertical)

    Returns:
        Tuple of (rows, cols)
    """
    if num_faces == 1:
        # f0 only: 16×16
        return (16, 16)
    elif num_faces == 2:
        if is_horizontal:
            # f0,f1: 16 rows × 32 cols
            return (16, 32)
        else:
            # f0,f2: 32 rows × 16 cols
            return (32, 16)
    elif num_faces == 4:
        # Full tile: 32×32
        return (32, 32)
    else:
        raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")


def calculate_matmul_output_faces(
    num_faces_in0: int,
    num_faces_in1: int,
    is_in0_horizontal: bool = True,
) -> int:
    """
    Calculate the number of output faces for matmul based on input face configurations.

    For matmul in0(M×K) × in1(K×N) = output(M×N):
    - Output rows (M) = in0's rows
    - Output cols (N) = in1's cols
    - Output elements = M × N
    - Output faces = min(output_elements / 256, 4)

    In 2-face mode, in0 and in1 use opposite layouts:
    - If in0 uses horizontal (f0,f1), in1 uses vertical (f0,f2)
    - If in0 uses vertical (f0,f2), in1 uses horizontal (f0,f1)

    Args:
        num_faces_in0: Number of faces for in0 (SrcB)
        num_faces_in1: Number of faces for in1 (SrcA)
        is_in0_horizontal: For 2-face mode, whether in0 uses horizontal layout (f0,f1)

    Returns:
        Number of output faces (1, 2, or 4)
    """
    # Get dimensions for in0
    a_rows, _ = get_face_dimensions(num_faces_in0, is_horizontal=is_in0_horizontal)

    # For 2-face mode, in1 uses opposite layout of in0
    is_in1_horizontal = not is_in0_horizontal if num_faces_in1 == 2 else True
    _, b_cols = get_face_dimensions(num_faces_in1, is_horizontal=is_in1_horizontal)

    # Calculate output dimensions
    output_elements = a_rows * b_cols
    output_faces = output_elements // 256  # Each face is 16×16 = 256 elements

    return output_faces


def validate_tile_dimensions(dimension: int, row_col_dim: int):
    """Validate that dimension is divisible by row/col."""
    if dimension < 0:
        raise ValueError(f"Dimension {dimension} must be positive!")
    elif row_col_dim < 0:
        raise ValueError(f"Row/col dimension {row_col_dim} must be positive!")
    elif dimension % row_col_dim != 0:
        raise ValueError(
            f"Dimension {dimension} must be divisible by Row/Column {row_col_dim}"
        )


def generate_matmul_dimension_combinations(
    max_tiles: int, kt_dims: Iterable[int] = range(1, 5)
) -> List[tuple]:
    """
    Generate valid matmul dimension pairs where result matrix size <= max_tiles.

    Produces in0(M×K) and in1(K×N) dimension pairs in elements (TILE_DIM multiples),
    constrained so the output M×N tile count does not exceed max_tiles.

    Args:
        max_tiles: Maximum size of result matrix in tiles (M×N tiles)
        kt_dims: K dimension sizes to test (in tiles)

    Returns:
        List[(in0_dims, in1_dims)] where in0_dims=[M, K], in1_dims=[K, N]

    Example:
        max_tiles=4
        - generates: ([32, 64], [64, 32]) → result 1×1 tiles
        - excludes: ([128, 32], [32, 128]) → result 4×4 = 16 tiles
    """

    return [
        ([mt_dim * TILE_DIM, kt_dim * TILE_DIM], [kt_dim * TILE_DIM, nt_dim * TILE_DIM])
        for mt_dim in range(1, max_tiles + 1)
        for nt_dim in range(1, max_tiles // mt_dim + 1)
        for kt_dim in kt_dims
    ]


def generate_matmul_tiny_tiles_combinations(max_tiles: int) -> List[tuple]:
    """
    Generate matmul dimension combinations for tiny (sub-32) tile configurations.

    Uses non-standard tile sizes where in0 has variable row heights (1, 2, 4, 8, 16)
    and in1 has variable column widths, for testing matmul with partial tiles.

    Args:
        max_tiles: Maximum number of tiles; determines in1 column range (32 to max_tiles*32)

    Returns:
        List[((in0_rows, in0_cols), (in1_rows, in1_cols))] of valid tiny-tile dimension pairs
    """
    valid_combinations = []
    tile_in0_rows = [1, 2, 4, 8, 16]
    tile_in0_columns = 32
    tile_in1_rows = 32
    tile_in1_columns = list(range(32, (max_tiles + 1) * 32, 32))

    return [
        ((tile_in0_row, tile_in0_columns), (tile_in1_rows, tile_in1_column))
        for tile_in0_row in tile_in0_rows
        for tile_in1_column in tile_in1_columns
    ]


def skip_matmul_combination(
    stochastic_rounding_mode: StochasticRounding,
    dest_acc: DestAccumulation,
    is_fpu_bfloat16: bool,
    kt_dim: int,
) -> bool:
    # Exposes a stochastic rounding bug in hw, leading to undeterministic failure due to accumulated precision loss in rounding across multiple tiles
    fpu_stochastic_modes = {StochasticRounding.Fpu, StochasticRounding.All}
    if (
        stochastic_rounding_mode in fpu_stochastic_modes
        and dest_acc == DestAccumulation.No
        and is_fpu_bfloat16
        and kt_dim >= 4
    ):
        return True
    return False


def generate_tile_dims(
    dimension: Tuple[list, list],
    in0_tile_r_dim: int = 32,
    in1_tile_c_dim: int = 32,  # TODO: generate tile dimensions based on input dimensions
) -> TileDimensions:
    num_rows = 32
    num_cols = 32
    input0_dims, input1_dims = dimension
    M, K1 = input0_dims[0], input0_dims[1]
    K2, N = input1_dims[0], input1_dims[1]

    # Verify K dimensions match for valid matmul
    assert (
        K1 == K2
    ), f"Matrix dimensions incompatible for multiplication: A[{M},{K1}] × B[{K2},{N}]"

    # Calculate output dimensions: A[M,K] × B[K,N] = C[M,N]
    output_dimensions = (M, N)

    validate_tile_dimensions(M, num_rows)
    validate_tile_dimensions(N, num_cols)
    validate_tile_dimensions(K1, num_cols)

    rt_dim = M // num_rows  # Row tiles in result
    ct_dim = N // num_cols  # Column tiles in result
    kt_dim = (
        K1 // num_cols
    )  # Inner dimension tiles rt_dim (input 0) = kt_dim = ct_dim (input 1) = 1

    # Calculate tile counts
    output_tile_cnt = rt_dim * ct_dim

    return TileDimensions(
        in0_dimensions=input0_dims,
        in1_dimensions=input1_dims,
        output_dimensions=output_dimensions,
        rt_dim=rt_dim,
        ct_dim=ct_dim,
        kt_dim=kt_dim,
        tile_cnt=output_tile_cnt,
        tile_cnt_in0=(input0_dims[0] * input0_dims[1]) // (32 * 32),
        tile_cnt_in1=(input1_dims[0] * input1_dims[1]) // (32 * 32),
        output_tile_cnt=output_tile_cnt,
        in0_tile_r_dim=in0_tile_r_dim,
        in0_tile_c_dim=32,
        in1_tile_r_dim=32,
        in1_tile_c_dim=in1_tile_c_dim,
    )


def generate_face_layout_config(num_faces: int) -> List[FaceLayoutConfig]:
    """
    Generate face layout configurations for the specified number of faces.

    Raises:
        ValueError: If num_faces is not 1, 2, or 4
    """
    if num_faces not in [1, 2, 4]:
        raise ValueError(f"num_faces must be 1, 2, or 4, got {num_faces}")

    # Configuration parameters for each num_faces
    config_params = {  # TODO: These can be removed when tiny tiles are supported for both in0 and in1
        1: [
            # FaceLayoutParameters(
            #     transpose_faces=Transpose.No,
            #     transpose_within=Transpose.No,
            #     partial_face=True,
            # ),
            # FaceLayoutParameters(
            #     transpose_faces=Transpose.Yes,
            #     transpose_within=Transpose.Yes,
            #     partial_face=True,
            # ),
        ],
        2: [  # TODO: Re-enable once 32x16 in1 tiles are supported - might be redundant after tiny tiles support
            # FaceLayoutParameters(
            #     transpose_faces=Transpose.No,
            #     transpose_within=Transpose.No,
            #     partial_face=False,
            # ),
            # FaceLayoutParameters(
            #     transpose_faces=Transpose.No,
            #     transpose_within=Transpose.No,
            #     partial_face=True,
            # ),
        ],
        4: [
            FaceLayoutParameters(
                transpose_faces=Transpose.No,
                transpose_within=Transpose.No,
                partial_face=False,
            ),
            FaceLayoutParameters(
                transpose_faces=Transpose.Yes,
                transpose_within=Transpose.Yes,
                partial_face=False,
            ),
        ],
    }

    # Calculate output faces based on input layouts
    # In _mask_tile: matrix A (is_matrix_B=False) uses f0,f1 (horizontal layout)
    output_num_faces = calculate_matmul_output_faces(
        num_faces_in0=num_faces,
        num_faces_in1=num_faces,
        is_in0_horizontal=True,
    )

    return [
        FaceLayoutConfig(
            num_faces_in0=num_faces,
            num_faces_in1=num_faces,
            num_faces=output_num_faces,
            unpack_transpose_faces=params.transpose_faces,
            unpack_transpose_within_face=params.transpose_within,
            partial_face_in0=params.partial_face,
            partial_face_in1=params.partial_face,
            partial_face_math=params.partial_face,
            partial_face_pack=params.partial_face,
        )
        for params in config_params[num_faces]
    ]


def generate_face_layout_config_sweep(math_matmul: bool) -> List[FaceLayoutConfig]:
    num_faces_list = [4] if math_matmul else [1, 2, 4]
    return [
        config
        for num_faces in num_faces_list
        for config in generate_face_layout_config(num_faces)
    ]


# ===========================================================
# Sweeping Functions: Generate All Matmul Test Configurations
# ===========================================================


def sweep_matmul(
    formats_list: List[FormatConfig],
    dest_acc_modes: List[DestAccumulation],
    all_stochastic_modes: List[StochasticRounding] = [StochasticRounding.No],
    dest_sync_modes: List[DestSync] = [DestSync.Half],
    math_matmul: bool = False,
) -> List[MatmulConfig]:
    combinations = []

    # Cache dimensions to avoid redundant computation
    dimensions_cache = {}

    # Pre-computed sets for fast membership testing
    bfloat16_formats = {DataFormat.Float16_b, DataFormat.Float32}
    fpu_stochastic_modes = {StochasticRounding.Fpu, StochasticRounding.All}

    for fmt in formats_list:
        is_fpu_bfloat16 = (
            fmt.input_format in bfloat16_formats
            and fmt.output_format in bfloat16_formats
        )

        for dest_acc in dest_acc_modes:
            if is_dest_acc_needed(fmt) and dest_acc == DestAccumulation.No:
                continue

            max_tiles = max_dest_tiles(
                dest_acc == DestAccumulation.Yes or is_dest_acc_needed(fmt)
            )

            # Use cached or newly generated dimensions
            dimensions_list = dimensions_cache.setdefault(
                max_tiles, generate_matmul_dimension_combinations(max_tiles)
            )

            for stochastic_mode in all_stochastic_modes:
                for dims in dimensions_list:
                    tile_dims = generate_tile_dims(dims)
                    if skip_matmul_combination(
                        stochastic_mode, dest_acc, is_fpu_bfloat16, tile_dims.kt_dim
                    ):
                        continue

                    for dest_sync in dest_sync_modes:
                        max_dst_index = get_max_dst_index(
                            dest_sync,
                            dest_acc == DestAccumulation.Yes,
                            tile_dims.tile_cnt,
                        )

                        face_layout_config_sweep = generate_face_layout_config_sweep(
                            math_matmul
                        )
                        for face_layout_config in face_layout_config_sweep:
                            # Don't add invalid variants. If these variants are added LLK_ASSERTs are hit in math_matmul and unpack_matmul tests.
                            # In test_config.py, when compiling the test itself, dest_acc is changed to DestAccumulation.Yes, which causes the assert to be hit.
                            # Furthermore, this combo is not valid because Float16_b has 8-bit exponent and Float16 has 5-bit exponent which, when doing calculations with these formats it needs to be expanded to Float32, which requires dest_acc to be true
                            if (
                                dest_acc == DestAccumulation.No
                                and fmt.input_format == DataFormat.Float16_b
                                and fmt.output_format == DataFormat.Float16
                            ):
                                continue

                            base_matmul_dims = MatmulConfig(
                                tile_dimensions=tile_dims,
                                face_layout_config=face_layout_config,
                                formats=fmt,
                                stochastic_rnd=stochastic_mode,
                                dst_index=0,
                                dest_sync=dest_sync,
                                dest_acc=dest_acc,
                            )

                            combinations.append(base_matmul_dims)

                            if max_dst_index != 0 and math_matmul:
                                # Create a new object with different dst_index since dataclass is immutable
                                edge_case_dims = MatmulConfig(
                                    tile_dimensions=tile_dims,
                                    face_layout_config=face_layout_config,
                                    formats=fmt,
                                    stochastic_rnd=stochastic_mode,
                                    dst_index=max_dst_index,
                                    dest_sync=dest_sync,
                                    dest_acc=dest_acc,
                                )
                                combinations.append(edge_case_dims)

    return combinations


def sweep_tiny_tiles_matmul(
    formats_list: List[FormatConfig],
    dest_acc_modes: List[DestAccumulation],
    all_stochastic_modes: List[StochasticRounding] = [StochasticRounding.No],
    dest_sync_modes: List[DestSync] = [DestSync.Half],
    math_matmul: bool = False,
) -> List[MatmulConfig]:
    combinations = []

    configs = []
    for dest_sync in dest_sync_modes:
        base_max_tiles = 8 if dest_sync == DestSync.Half else 16
        for fmt in formats_list:
            for dest_acc in dest_acc_modes:
                if is_dest_acc_needed(fmt) and dest_acc == DestAccumulation.No:
                    continue

                for stochastic_mode in all_stochastic_modes:
                    max_tiles = (
                        base_max_tiles // 2
                        if is_dest_acc_needed(fmt) or dest_acc == DestAccumulation.Yes
                        else base_max_tiles
                    )
                    configs.append(
                        {
                            "fmt": fmt,
                            "dest_acc": dest_acc,
                            "stochastic_mode": stochastic_mode,
                            "dest_sync": dest_sync,
                            "max_tiles": max_tiles,
                        }
                    )

    for config in configs:
        dimensions_list = generate_matmul_tiny_tiles_combinations(
            max_tiles=config["max_tiles"]
        )
        for dims in dimensions_list:
            # Generate tile dimensions for the tiny tiles
            input0_dims, input1_dims = dims
            tile_dims = generate_tile_dims(
                ([32, 32], input1_dims), in0_tile_r_dim=input0_dims[0]
            )

            # generate face layout for tiny tiles
            # Calculate output faces: in0 is 2-face horizontal, in1 is 4-face
            output_num_faces = calculate_matmul_output_faces(
                num_faces_in0=2,
                num_faces_in1=4,
                is_in0_horizontal=True,
            )
            face = FaceLayoutConfig(
                num_faces_in0=2,
                num_faces_in1=4,
                num_faces=output_num_faces,  # 2
                unpack_transpose_faces=Transpose.No,
                unpack_transpose_within_face=Transpose.No,
                partial_face_in0=True,  # SrcB
                partial_face_in1=False,  # SrcA
                partial_face_math=input0_dims[0] < 16,
                partial_face_pack=True,
            )

            max_dst_index = get_max_dst_index(
                config["dest_sync"],
                config["dest_acc"] == DestAccumulation.Yes,
                tile_dims.tile_cnt,
            )
            max_dst_indices = [0]
            if math_matmul and max_dst_index != 0:
                max_dst_indices.append(max_dst_index)

            for max_dst_idx in max_dst_indices:
                # Don't add invalid variants. If these variants are added LLK_ASSERTs are hit in math_matmul and unpack_matmul tests.
                # In test_config.py, when compiling the test itself, dest_acc is changed to DestAccumulation.Yes, which causes the assert to be hit.
                # Furthermore, this combo is not valid because Float16_b has 8-bit exponent and Float16 has 5-bit exponent which, when doing calculations with these formats it needs to be expanded to Float32, which requires dest_acc to be true
                if (
                    config["dest_acc"] == DestAccumulation.No
                    and config["fmt"].input_format == DataFormat.Float16_b
                    and config["fmt"].output_format == DataFormat.Float16
                ):
                    continue

                combinations.append(
                    MatmulConfig(
                        tile_dimensions=tile_dims,
                        face_layout_config=face,
                        formats=config["fmt"],
                        stochastic_rnd=config["stochastic_mode"],
                        dst_index=max_dst_idx,
                        dest_sync=config["dest_sync"],
                        dest_acc=config["dest_acc"],
                    )
                )

    return combinations


# (in0 tile, in1 tile) shape pairs, as (rows, cols), that the two sweeps above do not cover:
# - in1 32x16, used by TTNN tiny-tile matmuls for a 16-wide output (in0 1/2/4/8/16/32 x 32);
# - K = 16: in0 32x16 or 16x16 by in1 16x32.
# Pairs that _llk_math_matmul_init_ rejects (see matmul_supports_tensor_shapes) are not listed.
MATMUL_TILE_SHAPE_PAIRS = [((r, 32), (32, 16)) for r in (1, 2, 4, 8, 16, 32)] + [
    ((32, 16), (16, 32)),
    ((16, 16), (16, 32)),
]

# Tiny in0 by in1 32x32; the tiny-tile sweep above only runs kt_dim = 1, so use these with kt_dim > 1.
MATMUL_TINY_IN0_PAIRS = [((r, 32), (32, 32)) for r in (1, 2, 4, 8, 16)]


def _tile_num_faces(tile: Tuple[int, int]) -> int:
    rows, cols = tile
    return (2 if rows > 16 else 1) * (2 if cols > 16 else 1)


def sweep_matmul_tile_shape_pairs(
    formats_list: List[FormatConfig],
    dest_acc_modes: List[DestAccumulation],
    tile_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    ct_dims: Iterable[int] = (1, 2, 4),
    kt_dims: Iterable[int] = (1, 2),
    dest_sync: DestSync = DestSync.Half,
) -> List[MatmulConfig]:
    """Matmul configs for explicit (in0 tile, in1 tile) shape pairs, with rt_dim = 1.

    Each tile sits at the top-left of its own 32x32 slot of the stimuli (the rest is zero),
    the same way the tiny-tile sweep models in0 tiles shorter than 32 rows.
    """
    combinations = []
    for fmt in formats_list:
        for dest_acc in dest_acc_modes:
            if is_dest_acc_needed(fmt) and dest_acc == DestAccumulation.No:
                continue
            # Same invalid format combination the sweeps above skip.
            if (
                dest_acc == DestAccumulation.No
                and fmt.input_format == DataFormat.Float16_b
                and fmt.output_format == DataFormat.Float16
            ):
                continue
            for in0_tile, in1_tile in tile_pairs:
                assert (
                    in0_tile[1] == in1_tile[0]
                ), "in0 tile cols must match in1 tile rows"
                out_tile = (in0_tile[0], in1_tile[1])
                face = FaceLayoutConfig(
                    num_faces_in0=_tile_num_faces(in0_tile),
                    num_faces_in1=_tile_num_faces(in1_tile),
                    num_faces=_tile_num_faces(out_tile),
                    unpack_transpose_faces=Transpose.No,
                    unpack_transpose_within_face=Transpose.No,
                    partial_face_in0=in0_tile[0] < TILE_DIM,
                    partial_face_in1=in1_tile[0] < TILE_DIM,
                    partial_face_math=in0_tile[0] < 16,
                    partial_face_pack=out_tile[0] < TILE_DIM,
                )
                for ct_dim in ct_dims:
                    for kt_dim in kt_dims:
                        tile_dims = generate_tile_dims(
                            (
                                [TILE_DIM, kt_dim * TILE_DIM],
                                [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
                            ),
                            in0_tile_r_dim=in0_tile[0],
                            in1_tile_c_dim=in1_tile[1],
                        )
                        tile_dims.in0_tile_c_dim = in0_tile[1]
                        tile_dims.in1_tile_r_dim = in1_tile[0]
                        combinations.append(
                            MatmulConfig(
                                tile_dimensions=tile_dims,
                                face_layout_config=face,
                                formats=fmt,
                                stochastic_rnd=StochasticRounding.No,
                                dst_index=0,
                                dest_sync=dest_sync,
                                dest_acc=dest_acc,
                            )
                        )
    return combinations
