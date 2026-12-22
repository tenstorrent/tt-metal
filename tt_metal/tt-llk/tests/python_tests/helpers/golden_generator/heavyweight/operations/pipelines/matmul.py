# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Matmul, the MVMUL family."""

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, Transpose
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    FACE_C_DIM,
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
)

from ...data_transfer_blocks import Geometry
from ...data_transfer_blocks.units.fidelity import PhaseMemo
from ..chain import Chain, Dest, Out, Reg, Registers
from ..golden import Golden, OpConfig

#: Datums along one edge of a full tile.
TILE_DIM = DEFAULT_TILE_R_DIM

#: Datums of the inner dimension one MVMUL consumes. ``D[8,16] += B[8,16] *
#: A[16,16]``, so a 32-wide K takes two passes.
K_FACE_DIM = MAX_FACE_R_DIM


#: The src family each modelled 2x src format, the harness's
#: ``register_format_hint``, stores its expanded datums in.
SRC_2X_FAMILY = {
    DataFormat.MxFp4_2x_A: DataFormat.Float16,
    DataFormat.MxFp4_2x_B: DataFormat.Float16_b,
    DataFormat.Int8_2x: DataFormat.Int8,
}

#: Datums of the inner dimension one 2x MVMUL consumes. SrcA expands two
#: datums per element, so one pass covers a whole 32-wide K.
K_FACE_DIM_2X = TILE_DIM

#: ``(rows, cols)`` of one tile.
TileDims = Tuple[int, int]

FULL_TILE: TileDims = (DEFAULT_TILE_R_DIM, DEFAULT_TILE_C_DIM)


def tile_faces(dims: TileDims) -> Tuple[int, int, int]:
    """``(face_r_dim, num_faces_r_dim, num_faces_c_dim)`` of a tile.

    Up to 16 rows is one face row of that height, and 32 rows is two of 16.
    Worked out here rather than with ``get_tile_params``, which refuses the
    ``h x 16`` output of a tiny matmul.
    """
    rows, cols = dims
    face_r_dim = min(rows, MAX_FACE_R_DIM)
    if rows % face_r_dim or cols % FACE_C_DIM or rows > TILE_DIM or cols > TILE_DIM:
        raise ValueError(f"{rows}x{cols} is not a tile shape")
    return face_r_dim, rows // face_r_dim, cols // FACE_C_DIM


def tile_geometry(dims: TileDims, geometry: Geometry) -> Geometry:
    """`geometry` with the face count and height of a `dims` tile."""
    face_r_dim, faces_r, faces_c = tile_faces(dims)
    return geometry.but(num_faces=faces_r * faces_c, face_r_dim=face_r_dim)


@lru_cache(maxsize=None)
def face_order_permutation(dims: TileDims) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(to_logical, to_face_order)`` of a `dims` tile, each the other's inverse.

    Faces run row-major over the face grid and each face is row-major inside.
    An index map rather than a conversion of the data, so an integer register
    stays integer.
    """
    rows, cols = dims
    face_r_dim, _, faces_c = tile_faces(dims)
    r = torch.arange(rows).unsqueeze(1)
    c = torch.arange(cols).unsqueeze(0)
    face = (r // face_r_dim) * faces_c + c // FACE_C_DIM
    # Where each logical datum sits in face order, so gathering with it reads
    # the logical matrix out of a face-ordered register.
    to_logical = (
        face * face_r_dim * FACE_C_DIM + (r % face_r_dim) * FACE_C_DIM + c % FACE_C_DIM
    ).flatten()
    to_face_order = torch.empty_like(to_logical)
    to_face_order[to_logical] = torch.arange(rows * cols)
    return to_logical, to_face_order


def k_faces(dims_A: TileDims, k_face_dim: int = K_FACE_DIM) -> int:
    """MVMULs that cover the inner dimension, hence Dest writes per phase."""
    return dims_A[1] // k_face_dim


@lru_cache(maxsize=None)
def k_face_indices(
    dims_A: TileDims, dims_B: TileDims, k_face: int, k_face_dim: int = K_FACE_DIM
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flat indices of the slice each operand contributes to one MVMUL.

    ``(A columns, B rows)``, read straight from the face-ordered registers.
    Slicing per K face touches half the datums that permuting the whole tile
    would.
    """
    lo, hi = k_face * k_face_dim, (k_face + 1) * k_face_dim
    a_logical = face_order_permutation(dims_A)[0].reshape(dims_A)
    b_logical = face_order_permutation(dims_B)[0].reshape(dims_B)
    return a_logical[:, lo:hi], b_logical[lo:hi, :]


@lru_cache(maxsize=None)
def k_face_windows(
    dims_A: TileDims, dims_B: TileDims, k_face_dim: int = K_FACE_DIM
) -> Tuple[torch.Tensor, torch.Tensor]:
    """:func:`k_face_indices` of every K face, stacked as ``(k_face, row, column)``."""
    windows = [
        k_face_indices(dims_A, dims_B, k_face, k_face_dim)
        for k_face in range(k_faces(dims_A, k_face_dim))
    ]
    return torch.stack([a for a, _ in windows]), torch.stack([b for _, b in windows])


if TYPE_CHECKING:
    # Annotation only, since arch imports this module.
    from ..arch import Arch


@dataclass(frozen=True)
class MatmulLayout:
    """A is ``rt_dim x kt_dim`` tiles and B ``kt_dim x ct_dim``, both row-major.

    `tile_dims_A` and `tile_dims_B` are one tile of each, ``(rows, cols)``.
    An output tile is ``tile_dims_A[0] x tile_dims_B[1]``.
    """

    rt_dim: int = 1
    ct_dim: int = 1
    kt_dim: int = 1
    tile_dims_A: TileDims = FULL_TILE
    tile_dims_B: TileDims = FULL_TILE

    def __post_init__(self) -> None:
        # Tuples, so a list from a test parameter still hashes.
        object.__setattr__(self, "tile_dims_A", tuple(self.tile_dims_A))
        object.__setattr__(self, "tile_dims_B", tuple(self.tile_dims_B))
        for dims in (self.tile_dims_A, self.tile_dims_B):
            tile_faces(dims)
        if self.tile_dims_A[1] != self.tile_dims_B[0]:
            raise ValueError(
                f"an A tile of {self.tile_dims_A} has {self.tile_dims_A[1]} "
                f"columns but a B tile of {self.tile_dims_B} has "
                f"{self.tile_dims_B[0]} rows"
            )

    @property
    def tile_dims_out(self) -> TileDims:
        """One output tile, ``(rows, cols)``."""
        return (self.tile_dims_A[0], self.tile_dims_B[1])

    @property
    def tiles_per_output(self) -> int:
        """Each output tile sums ``kt_dim`` tile products."""
        return self.kt_dim


class MatmulGolden(Golden):
    """L1 -> SrcA, L1 -> SrcB -> product -> Dest -> L1.

    Decomposes into fidelity phases like an element-wise multiply, except the
    partial product is a matrix product. Accumulation is exact within one
    MVMUL and rounded at every Dest write, and one MVMUL covers only
    ``D[8,16] += B[8,16] * A[16,16]``, so a 32-wide K takes two. Hence one
    ``src_to_dest`` per (phase, K face). See `README.md`, "Accumulation: exact
    within one MVMUL, rounded at every Dest write".
    """

    op_name = "matmul"

    #: Which src register each stimulus lands in, so ``run([arg0, arg1])``
    #: gives ``arg0 @ arg1``. Every architecture puts the first operand in
    #: SrcB. See `README.md`, "Operand order".
    OPERAND_REGISTERS: Tuple[Reg, Reg] = (Reg.SRC_B, Reg.SRC_A)

    def __init__(
        self,
        math_fidelity: MathFidelity = MathFidelity.HiFi4,
        transpose_srcA: Union[bool, Transpose] = Transpose.No,
        arch: Optional["Arch"] = None,
        blocks=None,
        register_format_hint: Optional[DataFormat] = None,
    ):
        """`transpose_srcA` transposes every tile unpacked into SrcA, so B. A
        bool is taken as the `Transpose` it stands for."""
        super().__init__(arch, blocks)
        transpose_srcA = Transpose(transpose_srcA)
        if register_format_hint is not None:
            if register_format_hint not in SRC_2X_FAMILY:
                modelled = ", ".join(fmt.name for fmt in SRC_2X_FAMILY)
                raise ValueError(
                    f"matmul models the register formats {modelled}, not "
                    f"{register_format_hint}"
                )
            if math_fidelity != MathFidelity.LoFi:
                raise ValueError(
                    f"{register_format_hint} runs at LoFi only, got {math_fidelity}"
                )
            if transpose_srcA == Transpose.Yes:
                raise ValueError(
                    f"{register_format_hint} cannot transpose SrcA, the kernel "
                    f"has no 2x transpose"
                )
        self.math_fidelity = math_fidelity
        self.transpose_srcA = transpose_srcA
        self.register_format_hint = register_format_hint
        self.k_face_dim = K_FACE_DIM if register_format_hint is None else K_FACE_DIM_2X
        # The products of the tiles in the src registers, computed on the
        # first Dest write that reads them.
        self._products_memo = PhaseMemo()

    def _register_family(self) -> Optional[DataFormat]:
        """The src family the hint lands both inputs in, if there is a hint."""
        if self.register_format_hint is None:
            return None
        return SRC_2X_FAMILY[self.register_format_hint]

    def _default_src_format(self, cfg: OpConfig, index: int) -> DataFormat:
        """The hint's family, or the unpacker's own choice without one."""
        family = self._register_family()
        if family is None:
            return super()._default_src_format(cfg, index)
        return family

    def _resolve_dest_format(
        self,
        dest_format: Optional[DataFormat],
        in_format: DataFormat,
        dest_acc: bool,
    ) -> DataFormat:
        """A 16-bit Dest takes the hint's family, never the input's."""
        family = self._register_family()
        if family is not None and not dest_acc:
            if dest_format is None:
                dest_format = family
            elif dest_format != family:
                raise ValueError(
                    f"{self.register_format_hint} runs a {family} Dest, "
                    f"got dest_format={dest_format}"
                )
        return super()._resolve_dest_format(dest_format, in_format, dest_acc)

    def _check_register_format(self, cfg: OpConfig) -> None:
        """Refuse what the 2x path cannot run: a tile other than 32x32."""
        if self.register_format_hint is None:
            return
        layout = cfg.layout
        if (layout.tile_dims_A, layout.tile_dims_B) != (FULL_TILE, FULL_TILE):
            raise ValueError(
                f"{self.register_format_hint} is modelled on 32x32 tiles only, "
                f"got {layout.tile_dims_A} and {layout.tile_dims_B}"
            )

    def src_formats(self, cfg: OpConfig) -> Tuple[DataFormat, DataFormat]:
        """The src format each register holds, as ``(srcA, srcB)``.

        The phase schedule is per register, so :attr:`OPERAND_REGISTERS` has
        to be undone here rather than assumed.
        """
        by_register = {
            register: self._default_src_format(cfg, operand)
            for operand, register in enumerate(self.OPERAND_REGISTERS)
        }
        return by_register[Reg.SRC_A], by_register[Reg.SRC_B]

    def models_fidelity(self, cfg: OpConfig) -> bool:
        """Whether the product runs as accumulated partial products.

        The FPU's call, and it needs the input format: an integer datum has
        no mantissa to slice.
        """
        return self.blocks.fpu_models_fidelity(cfg.in_formats[0])

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """A product the FPU does not decompose is computed exactly here."""
        if not self.models_fidelity(cfg):
            self.blocks.fpu_warn_split_unmodelled(self.op_name)

    LAYOUT = MatmulLayout

    def output_tile_count(
        self, layout: MatmulLayout, operand_tiles: Sequence[int]
    ) -> int:
        """``rt_dim * ct_dim``, once A holds ``rt_dim * kt_dim`` tiles and B ``kt_dim * ct_dim``."""
        rt, ct, kt = layout.rt_dim, layout.ct_dim, layout.kt_dim
        if min(rt, ct, kt) <= 0:
            raise ValueError(
                f"rt_dim, ct_dim and kt_dim must be positive, got {rt}, {ct} and {kt}"
            )
        expected = [rt * kt, kt * ct]
        if list(operand_tiles) != expected:
            raise ValueError(
                f"operands hold {list(operand_tiles)} tiles, but rt_dim={rt}, "
                f"ct_dim={ct}, kt_dim={kt} needs {expected}"
            )
        return rt * ct

    @staticmethod
    def _check_run_geometry(geometry: Geometry) -> None:
        """Refuse a face count or height passed to ``run`` instead of the layout."""
        if (geometry.num_faces, geometry.face_r_dim) != (MAX_NUM_FACES, MAX_FACE_R_DIM):
            raise ValueError(
                f"matmul takes its tile shapes from MatmulLayout(tile_dims_A=..., "
                f"tile_dims_B=...), not from num_faces={geometry.num_faces} and "
                f"face_r_dim={geometry.face_r_dim}"
            )

    def operand_geometry(
        self, layout: MatmulLayout, geometry: Geometry, operand: int
    ) -> Geometry:
        """Operand 0 is in A tiles and operand 1 in B tiles."""
        self._check_run_geometry(geometry)
        dims = (layout.tile_dims_A, layout.tile_dims_B)[operand]
        return tile_geometry(dims, geometry)

    def output_geometry(self, layout: MatmulLayout, geometry: Geometry) -> Geometry:
        """``tile_dims_A[0] x tile_dims_B[1]``."""
        self._check_run_geometry(geometry)
        return tile_geometry(layout.tile_dims_out, geometry)

    def build_chain(self, cfg: OpConfig) -> Chain:
        """Output tile ``(r, c)`` is ``sum_k A(r, k) @ B(k, c)``, folded in Dest.
        With `transpose_srcA` each ``B(k, c)`` is transposed first, in place,
        since SrcA holds B, so the sum is over ``A(r, k) @ B(k, c).T``.

        K tile is the outer loop of the Dest writes, as in the kernel, and
        every Dest write rounds. Output tiles are independent and the src
        registers feed nothing but these writes, so one unpack per operand
        loads every K tile of every output tile, K tile major.
        """
        self._check_register_format(cfg)
        ct, kt = cfg.layout.ct_dim, cfg.layout.kt_dim
        unpack = {Reg.SRC_A: self.l1_to_srcA, Reg.SRC_B: self.l1_to_srcB}
        # The kernel can transpose only SrcA.
        transpose = {Reg.SRC_A: self.transpose_srcA, Reg.SRC_B: Transpose.No}
        chain = Chain()
        for group in self.tile_groups(cfg):
            dests = [Dest(out) for out in group]
            tiles_of = [
                (r * kt + k, k * ct + c)
                for k in range(kt)
                for r, c in (divmod(out, ct) for out in group)
            ]
            chain.then(
                *(
                    unpack[register](
                        cfg,
                        source=[
                            self.source(operand, tile_of[operand])
                            for tile_of in tiles_of
                        ],
                        into=register,
                        index=operand,
                        transpose=transpose[register],
                    )
                    for operand, register in enumerate(self.OPERAND_REGISTERS)
                )
            )
            for k in range(kt):
                self._k_tile_steps(chain, cfg, k, dests)
            chain.then(
                self.dest_to_l1(cfg, into=[Out(out) for out in group], source=dests)
            )
        return chain

    def _k_tile_steps(
        self, chain: Chain, cfg: OpConfig, k_tile: int, dest: Sequence[Dest]
    ) -> None:
        """One Dest write per (phase, K face), on every tile of `dest`. Only
        the very first one replaces Dest."""
        # A single-K-tile chain keeps its unprefixed step names.
        prefix = f"t{k_tile}" if cfg.tiles_per_output > 1 else ""
        if self.models_fidelity(cfg):
            srcA_format, srcB_format = self.src_formats(cfg)
            phases = tuple(
                self.blocks.fpu_phases(self.math_fidelity, srcA_format, srcB_format)
            )
            labels = [f"p{phase}" for phase in phases]
        else:
            # Still one write per K face. The missing mantissa split is a
            # separate gap from the Dest rounding between faces.
            phases = None
            labels = [""]
        for phase_index, label in enumerate(labels):
            for k_face in range(k_faces(cfg.layout.tile_dims_A, self.k_face_dim)):
                chain.then(
                    self.src_to_dest(
                        cfg,
                        partial(
                            self.k_face_product,
                            layout=cfg.layout,
                            k_tile=k_tile,
                            phases=phases,
                            phase_index=phase_index,
                            k_face=k_face,
                        ),
                        reads=(Reg.SRC_A, Reg.SRC_B),
                        into=dest,
                        accumulate=(k_tile, phase_index, k_face) != (0, 0, 0),
                        name=f"{self.op_name}[{prefix}{label}k{k_face}]",
                    )
                )

    # ------------------------------------------------------------------

    def k_face_product(
        self,
        regs: Registers,
        *,
        layout: MatmulLayout,
        k_tile: int,
        phases: Optional[Tuple[int, ...]],
        phase_index: int,
        k_face: int,
    ) -> torch.Tensor:
        """What one Dest write adds: phase ``phases[phase_index]`` of K face
        `k_face` of K tile `k_tile`.

        Every write multiplies tiles of the same two src registers, so the
        first one computes all of their products in one batched multiply and
        the rest read theirs back. The writes stay one step each, because each
        rounds Dest.
        """
        srcA, srcB = regs[Reg.SRC_A], regs[Reg.SRC_B]
        slots = self._products_memo.slots(srcA, srcB)
        key = (layout, phases)
        products = slots.get(key)
        if products is None:
            products = slots[key] = self._products(srcA, srcB, layout, phases)
        # The registers hold the K tiles one after another.
        return products[phase_index, k_face].reshape(layout.kt_dim, -1)[k_tile]

    def _products(
        self,
        srcA: torch.Tensor,
        srcB: torch.Tensor,
        layout: MatmulLayout,
        phases: Optional[Tuple[int, ...]],
    ) -> torch.Tensor:
        """Every (phase, K face) product of two src registers,
        ``(phase, k_face, datum)``.

        `phases` of None multiplies the whole operands, the exact product
        where the split is not modelled. Otherwise the FPU picks the windows
        of each phase. It carries non-finite operands on the first phase and
        zeroes them on the rest, so an infinity reaches each output position
        exactly once.
        """
        if phases is None:
            pairs = [(srcA, srcB)]
        else:
            pairs = [
                self.blocks.fpu_operand_halves(srcA, srcB, phase) for phase in phases
            ]
        return self._product(
            torch.stack([a for a, _ in pairs]),
            torch.stack([b for _, b in pairs]),
            layout,
        )

    @staticmethod
    def _face_slice(
        values: torch.Tensor, index: torch.Tensor, dims: TileDims
    ) -> torch.Tensor:
        """One operand's window of every K face of each tile, as the logical
        matrices to multiply, ``(pair, tile, k_face, row, column)``.

        A src register holds its tile face-ordered, so ``reshape(rows, cols)``
        is not the logical matrix: row 0 of a 32x32 tile is logical row 0
        columns 0-15 then logical row 1 columns 0-15. The leading entries line
        up, which is why the wrong answer looks plausible. `index` comes from
        :func:`k_face_windows` and carries both the rearrangement and the
        windows, converting nothing, so an integer register stays integer.
        """
        per_tile = dims[0] * dims[1]
        if values.shape[-1] % per_tile:
            raise ValueError(
                f"a {dims[0]}x{dims[1]} tile has {per_tile} datums, got "
                f"{values.shape[-1]}, which is not a whole number of tiles. "
                f"Multi-tile operands go through layout=MatmulLayout(...)."
            )
        return values.reshape(values.shape[0], -1, per_tile)[:, :, index]

    @staticmethod
    def _from_tile(matrix: torch.Tensor, dims: TileDims) -> torch.Tensor:
        """``(pair, tile, k_face, row, column)`` products back in face order,
        which is how Dest holds them, as ``(pair, k_face, datum)`` with one
        tile after another.

        Keeps the product's own type. An integer matmul accumulates in int64
        and reaches 2**35, so casting to ``Int32`` here would wrap negative
        before :func:`..storage.to_dest_storage` could saturate it, turning a
        clamp into a sign flip.
        """
        _, to_face_order = face_order_permutation(dims)
        pairs, tiles, faces = matrix.shape[:3]
        in_face_order = matrix.reshape(pairs, tiles, faces, -1)[..., to_face_order]
        return in_face_order.transpose(1, 2).reshape(pairs, faces, -1)

    def _product(
        self, srcA: torch.Tensor, srcB: torch.Tensor, layout: MatmulLayout
    ) -> torch.Tensor:
        """The matrix products of stacked operand pairs, ``(pair, k_face,
        datum)``, in this architecture's operand order.

        ``Dest = SrcB @ SrcA``, which with :attr:`OPERAND_REGISTERS` putting
        the first operand in SrcB gives ``arg0 @ arg1``. Both halves have to
        agree, since either alone transposes the result into something wrong
        everywhere but still plausible.

        The one place operand order lives, so a diverging subclass overrides
        this rather than both the exact and the per-phase paths. Each K face
        is a slice of the inner dimension, columns of A and rows of B. It is
        16 wide, or the whole 32 with a 2x register format.
        """
        a_index, b_index = k_face_windows(
            layout.tile_dims_A, layout.tile_dims_B, self.k_face_dim
        )
        product = self.blocks.fpu_sum_of_products(
            self._face_slice(srcB, a_index, layout.tile_dims_A),
            self._face_slice(srcA, b_index, layout.tile_dims_B),
        )
        return self._from_tile(product, layout.tile_dims_out)
