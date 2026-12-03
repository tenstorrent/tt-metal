# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Per-operation goldens.

An operation declares its own pipeline in :meth:`Golden.build_chain`, the
sequence of data-transfer blocks and maths the hardware runs.
:meth:`Golden.run` executes it.

The block methods here return a :class:`~.chain.Step` rather than doing the
work, so an op composes them into a chain and the chain runs it later. They live
here rather than in :mod:`.chain` because they need the architecture's blocks,
and a chain deliberately knows nothing about hardware.

Writing a test never involves the data-transfer blocks: name the operation and
the architecture, then call it with tensors.

    golden = get_golden(Op.DataCopy, QUASAR)
    result = golden.run(stimuli, in_format, out_format)
"""

from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
from helpers.data_format_inference import effective_dest_acc
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, PackerReluType, StochasticRounding
from helpers.tile_constants import MAX_FACE_R_DIM, MAX_NUM_FACES, MAX_TILE_ELEMENTS

from ..data_transfer_blocks import PackEdgeMask
from ..data_transfer_blocks.data_transfer_blocks import (
    DEST_32_BIT_FORMATS,
    DataTransferBlocks,
    as_dest_acc,
)
from ..data_transfer_blocks.l1_codec import datums_per_tile, tile_bytes_for
from .chain import Chain, In, Reg, Registers, Slot, StageRecord, Step

if TYPE_CHECKING:
    # arch imports this module to build its table of pipelines, so the name is
    # only borrowed for the annotation and never at run time.
    from .arch import Arch


@dataclass
class OpConfig:
    """How one invocation of an operation is configured.

    Not a register file. This is the set of knobs the chain is *built* from,
    fixed before it runs. Data flows through :class:`~.chain.Registers`.
    """

    in_formats: Sequence[DataFormat]
    out_format: DataFormat
    dest_format: DataFormat
    geometry: Dict = field(default_factory=dict)
    tiles_per_output: int = 1
    relu_type: PackerReluType = PackerReluType.NoRelu
    relu_threshold: float = 0.0
    edge_mask: Optional[PackEdgeMask] = None
    stoch_rnd: StochasticRounding = StochasticRounding.No


def check_source_layout(
    tile_count: int, geometry: Dict, dense_layout: bool = False
) -> None:
    """Refuse a stimuli layout this model cannot infer.

    ``pack_to_l1`` lays tiles out back to back, ``datums_per_tile`` apart. The
    harness has two writers and only one of them matches that:

    * ``write_matrix_w_tile_dimensions`` (``use_dense_tile_dimensions=True``)
      strides the source by the tile's own datum count, same as here.
    * ``write_matrix``, the default, always strides the source by
      ``MAX_TILE_ELEMENTS`` regardless of tile size, writing only
      ``num_faces * face_r_dim * 16`` of each stride.

    They coincide only when a tile *is* ``MAX_TILE_ELEMENTS`` datums, or when
    there is a single tile and the stride never applies.
    """
    per_tile = datums_per_tile(**geometry)
    if not dense_layout and tile_count > 1 and per_tile != MAX_TILE_ELEMENTS:
        raise ValueError(
            f"{tile_count} tiles of {per_tile} datums is ambiguous: this packs "
            f"tiles {per_tile} apart, but StimuliConfig.write_matrix strides the "
            f"source by {MAX_TILE_ELEMENTS} for any tile size, so the two agree "
            f"only at {MAX_TILE_ELEMENTS} datums per tile or on a single tile. "
            f"If the stimuli came from use_dense_tile_dimensions=True, which "
            f"strides by the tile's own size, say so with dense_layout=True, "
            f"since this cannot tell from the tensor alone. Otherwise hand over real "
            f"L1 buffers with run_l1."
        )


def is_l1_image(operand) -> bool:
    """Whether `operand` is already an L1 image, as opposed to a tensor to pack."""
    return isinstance(operand, (bytes, bytearray, memoryview))


PACK_EFFECT_KEYWORDS = frozenset(
    {"relu_type", "relu_threshold", "edge_mask", "stoch_rnd"}
)


def check_pack_effects(pack_effects: Dict) -> Dict:
    """Reject a keyword that would otherwise fail later, inside OpConfig.

    ``run`` funnels its surplus keywords into :class:`OpConfig`, so a misspelled
    argument surfaces as an OpConfig error naming a class the caller never
    mentioned. Checking here names the caller's own options instead.
    """
    unknown = sorted(set(pack_effects) - PACK_EFFECT_KEYWORDS)
    if unknown:
        raise TypeError(
            f"got unexpected keyword argument(s) {unknown}. The surplus "
            f"keywords are the pack effects "
            f"{sorted(PACK_EFFECT_KEYWORDS)}."
        )
    return pack_effects


class Golden:
    """An operation, expressed as a chain of data-transfer blocks."""

    op_name: str = "golden"

    def __init__(
        self,
        arch: Optional["Arch"] = None,
        blocks: Optional[DataTransferBlocks] = None,
    ):
        """Bind the architecture this golden runs on.

        `arch` says which blocks to use, as either a ``ChipArchitecture`` or
        one of :mod:`.arch`'s profiles. Use the factories there rather than
        passing it by hand. `blocks` overrides the profile's blocks, which a
        test uses to drive one architecture's op through another's blocks.
        """
        if arch is None and blocks is None:
            raise TypeError(
                f"{type(self).__name__} has no architecture. Build it with "
                f"get_golden(op, arch, ...), or pass arch= / blocks= explicitly."
            )
        if arch is not None:
            # Imported here rather than at the top: arch imports this module to
            # build its table of pipelines, so the dependency only runs one way
            # until a golden is actually constructed.
            from .arch import profile_for

            arch = profile_for(arch)
        self.arch = arch
        self.blocks = blocks if blocks is not None else arch.blocks()
        #: The chain the most recent run built, and the format its Dest was
        #: held in. Both are rewritten by every run and are there for a failing
        #: test to print, so read them straight after the run that interests
        #: you. A golden shared between two runs only remembers the second.
        self.last_chain: Optional[Chain] = None
        self.last_dest_format: Optional[DataFormat] = None

    # ------------------------------------------------------------------
    # What an operation declares
    # ------------------------------------------------------------------

    def chain_for(self, cfg: OpConfig) -> Chain:
        """The chain a run goes through, recorded and warned about once.

        :meth:`build_chain` is left free of side effects so that anything
        wanting to look at a chain, which `last_chain` invites, can build one
        without warning the caller again. Everything that runs a chain comes
        through here instead.
        """
        chain = self.build_chain(cfg)
        self.last_chain = chain
        self.warn_unmodelled(cfg)
        return chain

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """Say what this operation cannot model on this architecture.

        Called once per run. The base operation models everything it claims to,
        so this is where a pipeline with a gap puts the warning rather than in
        the middle of building its chain.
        """

    def build_chain(self, cfg: OpConfig) -> Chain:
        """The pipeline this operation runs. Every op declares its own."""
        raise NotImplementedError

    @staticmethod
    def source(operand: int, tile: int = 0) -> In:
        """Register holding one operand's L1 buffer for one tile of a block."""
        return In(operand, tile)

    # ------------------------------------------------------------------
    # The data-transfer blocks, as chainable steps
    # ------------------------------------------------------------------

    def _default_src_format(self, cfg: OpConfig, index: int) -> DataFormat:
        """The src format the kernel unpacks input `index` into, when none is named.

        A Float32 input does not name its own src family, which is the guess
        `Unpack.l1_to_src` refuses to make. The harness picks from the output
        format in `infer_unpack_out`, this picks from Dest, and on the derived
        path the two land in the same place for every output format, because
        Dest comes from the same input and the same `dest_acc`.
        `test_the_float32_src_family_matches_the_harness` pins that.

        It does not call `infer_unpack_out`, which answers a different
        question. That one gives the value for the unpacker's config field,
        where a block-float or fp8 input keeps its L1 name instead of naming
        what the register ends up holding.
        """
        l1_format = cfg.in_formats[index]
        if l1_format in (DataFormat.Float32, DataFormat.Tf32) and cfg.dest_format in (
            DataFormat.Float16,
            DataFormat.Float16_b,
        ):
            return cfg.dest_format
        return self.blocks.src_format(l1_format)

    def _l1_to_register(
        self,
        cfg: OpConfig,
        register: Reg,
        source: Slot,
        into: Slot,
        index: int,
        src_format: Optional[DataFormat],
    ) -> Step:
        """One unpack step, L1 -> `register`."""
        l1_format = cfg.in_formats[index]
        fmt = src_format or self._default_src_format(cfg, index)
        # A real attribute reference rather than a name built from a string:
        # a rename now breaks where grep and the linter can see it, instead of
        # at run time on whichever path happens to use that register.
        unpack = {
            Reg.SRC_A: self.blocks.l1_to_srcA,
            Reg.SRC_B: self.blocks.l1_to_srcB,
        }[register]

        def run(regs: Registers) -> None:
            regs[into] = unpack(regs[source], l1_format, fmt, **cfg.geometry)

        return Step(f"l1_to_{register}({source})", run, reads=(source,), writes=(into,))

    def _dest_to_register(
        self,
        cfg: OpConfig,
        register: Reg,
        source: Slot,
        into: Slot,
        src_format: Optional[DataFormat],
    ) -> Step:
        """One Dest-feedback step, Dest -> `register`."""
        fmt = src_format or self._default_src_format(cfg, 0)
        convert = {
            Reg.SRC_A: self.blocks.dest_to_srcA,
            Reg.SRC_B: self.blocks.dest_to_srcB,
        }[register]

        def run(regs: Registers) -> None:
            # The conversion branches on the **Dest** format, and the src format
            # only decides whether a wide Dest gets its exponent rebiased.
            regs[into] = convert(regs[source], cfg.dest_format, fmt)

        return Step(
            f"dest_to_{register}({source})", run, reads=(source,), writes=(into,)
        )

    def l1_to_srcA(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Reg.SRC_A,
        index: int = 0,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcA."""
        return self._l1_to_register(cfg, Reg.SRC_A, source, into, index, src_format)

    def l1_to_srcB(
        self,
        cfg: OpConfig,
        source: Slot = In(1),
        into: Slot = Reg.SRC_B,
        index: int = 1,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcB."""
        return self._l1_to_register(cfg, Reg.SRC_B, source, into, index, src_format)

    def l1_to_srcS(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Reg.SRC_S,
        index: int = 0,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Unpack the L1 buffer in `source` into srcS."""
        l1_format = cfg.in_formats[index]
        dest_acc = cfg.dest_format in DEST_32_BIT_FORMATS

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.l1_to_srcS(
                regs[source], l1_format, src_format, dest_acc=dest_acc, **cfg.geometry
            )

        return Step(f"l1_to_srcS({source})", run, reads=(source,), writes=(into,))

    def l1_to_dest(
        self,
        cfg: OpConfig,
        source: Slot = In(0),
        into: Slot = Reg.DEST,
        index: int = 0,
    ) -> Step:
        """Seed Dest straight from an L1 buffer, bypassing the src registers.

        Not shared with :meth:`_l1_to_register`, whose third argument is a src
        format where this one takes the Dest format.
        """
        l1_format = cfg.in_formats[index]
        # Read off the Dest format, the way l1_to_srcS does. Left at the
        # default, a 32-bit Dest is refused as a 16-bit one the caller asked
        # to widen.
        dest_acc = cfg.dest_format in DEST_32_BIT_FORMATS

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.l1_to_dest(
                regs[source],
                l1_format,
                cfg.dest_format,
                dest_acc=dest_acc,
                **cfg.geometry,
            )

        return Step(f"l1_to_dest({source})", run, reads=(source,), writes=(into,))

    def dest_to_srcA(
        self,
        cfg: OpConfig,
        source: Slot = Reg.DEST,
        into: Slot = Reg.SRC_A,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Feed Dest back into SrcA, re-quantized to src-register precision."""
        return self._dest_to_register(cfg, Reg.SRC_A, source, into, src_format)

    def dest_to_srcB(
        self,
        cfg: OpConfig,
        source: Slot = Reg.DEST,
        into: Slot = Reg.SRC_B,
        src_format: Optional[DataFormat] = None,
    ) -> Step:
        """Feed Dest back into SrcB, re-quantized to src-register precision."""
        return self._dest_to_register(cfg, Reg.SRC_B, source, into, src_format)

    def dest_to_l1(
        self, cfg: OpConfig, into: Slot = Reg.OUT, source: Slot = Reg.DEST
    ) -> Step:
        """Pack Dest out to the L1 buffer `into`, with the packer's effects."""

        def run(regs: Registers) -> None:
            regs[into] = self.blocks.dest_to_l1(
                regs[source],
                cfg.out_format,
                cfg.dest_format,
                relu_type=cfg.relu_type,
                relu_threshold=cfg.relu_threshold,
                edge_mask=cfg.edge_mask,
                stoch_rnd=cfg.stoch_rnd,
                **cfg.geometry,
            )

        return Step(f"dest_to_l1({into})", run, reads=(source,), writes=(into,))

    def src_to_dest(
        self,
        cfg: OpConfig,
        fn: Callable[[Registers], torch.Tensor],
        *,
        reads: Sequence[Slot] = (Reg.SRC_A,),
        into: Slot = Reg.DEST,
        accumulate: bool = False,
        name: Optional[str] = None,
    ) -> Step:
        """The maths between the src registers and Dest.

        `fn` supplies the arithmetic, which is the operation's business, and the
        block decides how the result lands in a Dest slot.

        `name` labels the step in a trace. It defaults to the operation's name,
        which is right for the step that *is* the operation. Pass it when a
        chain has a second src-to-Dest step that is something else, such as the
        datacopy that seeds Dest in a reuse-dest chain.

        With `accumulate`, the result is added to what Dest already holds rather
        than replacing it, and each pass rounds to Dest precision which is what
        lets a multi-pass op be written as a loop.
        """

        # Accumulating reads Dest as well as the src registers, so declare it:
        # otherwise dry_run calls an accumulate-before-any-write chain sound.
        declared_reads = tuple(reads)
        if accumulate and into not in declared_reads:
            declared_reads += (into,)

        def run(regs: Registers) -> None:
            # Subscript, not .get, since a missing Dest here means the chain put an
            # accumulating step before anything wrote the slot.
            current = regs[into] if accumulate else None
            regs[into] = self.blocks.src_to_dest(fn(regs), cfg.dest_format, current)

        if name is None:
            name = f"{self.op_name}+=" if accumulate else self.op_name
        elif accumulate:
            name = f"{name}+="
        return Step(name, run, reads=declared_reads, writes=(into,))

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def _promote_dest_acc(
        self,
        in_format: DataFormat,
        out_format: DataFormat,
        dest_acc: Union[bool, DestAccumulation],
    ) -> bool:
        """`dest_acc` as the device ran it, not as the caller asked for it.

        The harness's own rule, so the golden promotes exactly where
        ``TestConfig`` does rather than restating when. The architecture is
        passed rather than left to default: without it the rule reads the chip
        this session targets, which is the wrong answer for a host test
        driving another architecture's blocks.
        """
        if not isinstance(dest_acc, DestAccumulation):
            dest_acc = DestAccumulation.Yes if dest_acc else DestAccumulation.No
        return as_dest_acc(
            effective_dest_acc(
                in_format, out_format, dest_acc, arch=self.blocks.chip_architecture
            )
        )

    def _check_promoted_dest_format(
        self,
        in_format: DataFormat,
        out_format: DataFormat,
        dest_format: DataFormat,
    ) -> None:
        """Blame the promotion, not a dest_acc the caller never passed.

        Without this, resolve_dest_format sees the promoted dest_acc and tells
        a caller who passed False to pass False.
        """
        if dest_format in DEST_32_BIT_FORMATS:
            return
        raise ValueError(
            f"a {in_format} input with a {out_format} output is the "
            f"combination TestConfig promotes to dest_acc=Yes, so the device "
            f"runs a 32-bit Dest even though this call passed dest_acc=False. "
            f"dest_format={dest_format} is 16-bit, so it is not the Dest that "
            f"runs. Pass a 32-bit dest_format, or leave it as None to derive "
            f"one."
        )

    def _make_config(
        self,
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        operands: int,
        geometry: Dict,
        tiles_per_output: int,
        dest_format: Optional[DataFormat],
        dest_acc: Union[bool, DestAccumulation],
        pack_effects: Dict,
    ) -> Tuple[List[DataFormat], OpConfig]:
        """Normalise one run's arguments into an :class:`OpConfig`.

        Returns the expanded `in_formats` alongside the config, since a single
        format given for several operands has to be broadcast before use.

        Also applies the architecture's `dest_acc` promotion, so a caller may
        pass the `dest_acc` its test asked for rather than the one
        ``TestConfig`` quietly substituted. See :meth:`_promote_dest_acc`.
        """
        if isinstance(in_formats, DataFormat):
            in_formats = [in_formats] * operands
        in_formats = list(in_formats)
        asked_for = as_dest_acc(dest_acc)
        # Operand 0 alone, matching the harness: param_config applies the rule
        # as effective_dest_acc(formats.input_format, ...), so a binary op with
        # a distinct input_format_B is promoted on A's format on the device too.
        # models_fidelity reads in_formats[0] for the same reason.
        dest_acc = self._promote_dest_acc(in_formats[0], out_format, dest_acc)
        if dest_acc and not asked_for and dest_format is not None:
            self._check_promoted_dest_format(in_formats[0], out_format, dest_format)
        cfg = OpConfig(
            in_formats=in_formats,
            out_format=out_format,
            dest_format=self.blocks.resolve_dest_format(
                dest_format, in_formats[0], dest_acc
            ),
            geometry=geometry,
            tiles_per_output=tiles_per_output,
            **check_pack_effects(pack_effects),
        )
        self.last_dest_format = cfg.dest_format
        return in_formats, cfg

    def _tile_to_l1(
        self, values: torch.Tensor, index: int, fmt: DataFormat, geometry: Dict
    ) -> bytearray:
        """Tile `index` of `values`, packed the way the harness writes L1."""
        per_tile = datums_per_tile(**geometry)
        chunk = values.reshape(-1)[index * per_tile : (index + 1) * per_tile]
        return self.blocks.pack_to_l1(chunk, fmt, **geometry)

    def _operand_tiles(
        self, operand: int, values, fmt: DataFormat, geometry: Dict
    ) -> int:
        """Whole tiles in one operand, tensor or L1 image."""
        if is_l1_image(values):
            return self._image_tiles(operand, values, fmt, geometry)
        per_tile = datums_per_tile(**geometry)
        tiles, remainder = divmod(values.reshape(-1).numel(), per_tile)
        if remainder or not tiles:
            raise ValueError(
                f"operand {operand} has {values.reshape(-1).numel()} datums, "
                f"which is not a whole number of {per_tile}-datum tiles"
            )
        return tiles

    def _operand_tile(
        self, values, index: int, fmt: DataFormat, geometry: Dict, tiles: int
    ):
        """One tile of an operand as L1 bytes, packing only if it is a tensor.

        An image is sliced rather than repacked, which is the point of handing
        one over: the golden reads the bytes the device read.
        """
        if is_l1_image(values):
            tile_bytes = len(values) // tiles
            return values[index * tile_bytes : (index + 1) * tile_bytes]
        return self._tile_to_l1(values, index, fmt, geometry)

    def pack_stimuli(
        self,
        stimuli: Union[torch.Tensor, Sequence[torch.Tensor]],
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        *,
        num_faces: int = MAX_NUM_FACES,
        face_r_dim: int = MAX_FACE_R_DIM,
    ) -> List[bytes]:
        """Each operand's L1 image: the bytes :meth:`run` would lay out for it.

        For packing the stimuli once per test. Hand the images to :meth:`run`
        in place of the tensors, and to ``StimuliConfig`` as its buffers, which
        writes bytes to L1 verbatim. The device then reads the very bytes the
        golden read, and neither side packs them a second time.

        Tiles sit back to back, ``datums_per_tile`` apart in the tensor, which
        is the ``use_dense_tile_dimensions=True`` layout.
        """
        if isinstance(stimuli, torch.Tensor):
            stimuli = [stimuli]
        if isinstance(in_formats, DataFormat):
            in_formats = [in_formats] * len(stimuli)
        geometry = dict(num_faces=num_faces, face_r_dim=face_r_dim)
        return [
            bytes(self.blocks.pack_to_l1(tensor, fmt, **geometry))
            for tensor, fmt in zip(stimuli, in_formats)
        ]

    @staticmethod
    def _image_tiles(operand: int, image, fmt: DataFormat, geometry: Dict) -> int:
        """Whole tiles in an operand handed over as an L1 image."""
        tile_bytes = tile_bytes_for(fmt, **geometry)
        tiles, remainder = divmod(len(image), tile_bytes)
        if remainder or not tiles:
            raise ValueError(
                f"operand {operand} is an L1 image of {len(image)} bytes, which "
                f"is not a whole number of {tile_bytes}-byte {fmt} tiles at "
                f"{geometry}"
            )
        return tiles

    def run(
        self,
        stimuli: Union[torch.Tensor, Sequence[torch.Tensor]],
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        dest_acc: Union[bool, DestAccumulation] = False,
        dest_format: Optional[DataFormat] = None,
        num_faces: int = MAX_NUM_FACES,
        face_r_dim: int = MAX_FACE_R_DIM,
        num_tiles_per_output: int = 1,
        dense_layout: bool = False,
        trace: Optional[List[StageRecord]] = None,
        **pack_effects,
    ) -> torch.Tensor:
        """Run the operation on stimuli tensors and return the result values.

        Takes and returns what a test has: tensors. The blocks only ever handle
        L1 bytes, so this is the adapter on either side of the chain.

        An operand may also be an L1 image from :meth:`pack_stimuli`, which is
        used as it is and not packed again.
        """
        if isinstance(stimuli, torch.Tensor) or is_l1_image(stimuli):
            stimuli = [stimuli]
        geometry = dict(num_faces=num_faces, face_r_dim=face_r_dim)

        per_tile = datums_per_tile(**geometry)
        tensors = [operand for operand in stimuli if not is_l1_image(operand)]
        for operand, tensor in enumerate(stimuli):
            if not is_l1_image(tensor) and tensor.numel() % per_tile:
                raise ValueError(
                    f"operand {operand} has {tensor.numel()} datums, which is not "
                    f"a whole number of {per_tile}-datum tiles"
                )
        if len({tensor.numel() for tensor in tensors}) > 1:
            raise ValueError(
                f"operands differ in size: "
                f"{[tensor.numel() for tensor in tensors]} datums"
            )
        in_formats, cfg = self._make_config(
            in_formats,
            out_format,
            operands=len(stimuli),
            geometry=geometry,
            tiles_per_output=num_tiles_per_output,
            dest_format=dest_format,
            dest_acc=dest_acc,
            pack_effects=pack_effects,
        )
        tile_counts = [
            (
                self._image_tiles(i, operand, fmt, geometry)
                if is_l1_image(operand)
                else operand.numel() // per_tile
            )
            for i, (operand, fmt) in enumerate(zip(stimuli, in_formats))
        ]
        if len(set(tile_counts)) > 1:
            raise ValueError(f"operands differ in size: {tile_counts} tiles")
        # An image states its own layout. Only a tensor leaves it to be inferred.
        dense_layout = dense_layout or not tensors
        if num_tiles_per_output > 1:
            return self._run_blocked(
                stimuli, in_formats, cfg, trace, tile_counts[0], dense_layout
            )
        # Lay the stimuli out in L1 the way the harness does, so the chain
        # reads the bytes the hardware read.
        check_source_layout(tile_counts[0], geometry, dense_layout)
        regs = Registers(
            {
                In(i): (
                    t if is_l1_image(t) else self.blocks.pack_to_l1(t, f, **geometry)
                )
                for i, (t, f) in enumerate(zip(stimuli, in_formats))
            }
        )
        self.chain_for(cfg)
        ignored = self.last_chain.unread([self.source(i) for i in range(len(stimuli))])
        if ignored:
            raise ValueError(
                f"{type(self).__name__} was given {len(stimuli)} operands but "
                f"its chain never reads {[str(n) for n in ignored]}, so they "
                f"would be dropped "
                f"and the result computed from the rest. Pass only the "
                f"operands this operation takes."
            )
        l1_out = self.last_chain.run(regs, result=Reg.OUT, trace=trace)
        return self.blocks.unpack_from_l1(l1_out, out_format, **geometry)

    def _run_blocked(
        self,
        stimuli: Sequence[torch.Tensor],
        in_formats: Sequence[DataFormat],
        cfg: OpConfig,
        trace: Optional[List[StageRecord]],
        total_tiles: int,
        dense_layout: bool = False,
    ) -> torch.Tensor:
        """Run one chain per block of `cfg.tiles_per_output` input tiles.

        Each block folds its tiles into a single Dest and packs once, so the
        output holds one tile per block rather than one per input tile.
        """
        depth = cfg.tiles_per_output
        if total_tiles % depth:
            raise ValueError(
                f"{total_tiles} input tiles is not a multiple of the "
                f"{depth} tiles accumulated per Dest"
            )

        check_source_layout(total_tiles, cfg.geometry, dense_layout)
        chain = self.chain_for(cfg)

        staged = [
            self.source(operand, tile)
            for tile in range(depth)
            for operand in range(len(stimuli))
        ]
        ignored = chain.unread(staged)
        if ignored:
            raise ValueError(
                f"{type(self).__name__} was given {depth} tiles per output but "
                f"its chain never reads {ignored}, so those tiles would be "
                f"dropped and the result would be computed from tile 0 alone. "
                f"This op does not fold tiles into one Dest: pass "
                f"num_tiles_per_output=1, or give it a chain that consumes "
                f"every staged tile."
            )
        # Every operand's whole L1 image, packed once. A tile's bytes do not
        # depend on its neighbours, so slicing the image gives each block the
        # bytes that packing its tiles one at a time would.
        images = [
            (
                (
                    values
                    if is_l1_image(values)
                    else self.blocks.pack_to_l1(values, fmt, **cfg.geometry)
                ),
                tile_bytes_for(fmt, **cfg.geometry),
            )
            for values, fmt in zip(stimuli, in_formats)
        ]
        packed_blocks = bytearray()
        for block in range(total_tiles // depth):
            regs = Registers()
            for tile in range(depth):
                index = block * depth + tile
                for operand, (image, tile_bytes) in enumerate(images):
                    regs[self.source(operand, tile)] = image[
                        index * tile_bytes : (index + 1) * tile_bytes
                    ]
            packed_blocks.extend(
                chain.run(regs, result=Reg.OUT, trace=trace, block=block)
            )
        return self.blocks.unpack_from_l1(packed_blocks, cfg.out_format, **cfg.geometry)

    def run_l1(
        self,
        l1_buffers: Union[Sequence, Mapping[Slot, Sequence[int]], Registers],
        cfg: OpConfig,
        *,
        trace=None,
    ) -> Sequence[int]:
        """Run on L1 buffers and return an L1 buffer, for chaining ops together."""

        if isinstance(l1_buffers, Registers):
            regs = Registers({n: l1_buffers[n] for n in l1_buffers.slots()})
        elif isinstance(l1_buffers, Mapping):
            regs = Registers(l1_buffers)
        else:
            regs = Registers({In(i): b for i, b in enumerate(l1_buffers)})
        chain = self.chain_for(cfg)

        inputs = chain.inputs()
        missing = [name for name in inputs if name not in regs]
        unused = chain.unread(regs.slots())
        if missing or unused:
            raise ValueError(
                f"{type(self).__name__}'s chain reads "
                f"{[str(n) for n in inputs]}. "
                + (f"It is missing {[str(n) for n in missing]}. " if missing else "")
                + (f"It never reads {[str(n) for n in unused]}. " if unused else "")
                + "Pass the buffers as a mapping keyed by register name."
            )

        # run_l1 takes a prebuilt cfg, so _make_config never ran for it.
        self.last_dest_format = cfg.dest_format
        return chain.run(regs, result=Reg.OUT, trace=trace)
