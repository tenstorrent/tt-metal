# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The Quasar Vector Unit (SFPU), one instruction at a time.

Dst is a grid of 16-bit cells, an LReg is 32 lanes of 32 bits seen as 4 rows
of 8, and every instruction is the ISA functional model of its Quasar form,
transcribed lanewise. See `README.md`, "units/sfpu.py".

Values are held as the bit patterns the hardware keeps, in int64 tensors so
that unsigned 32-bit arithmetic never overflows.
"""

from enum import IntEnum, IntFlag

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_dict

LANES = 32
_LANE = torch.arange(LANES)
_MASK32 = 0xFFFFFFFF
_SIGN = 0x80000000
_MAG = 0x7FFFFFFF


class Mod0(IntEnum):
    """The Dst data format of an SFPLOAD or SFPSTORE, MOD0_FMT_* in the ISA."""

    SRCB = 0
    FP16 = 1
    BF16 = 2
    FP32 = 3
    INT32 = 4
    INT8 = 5
    UINT16 = 6
    HI16 = 7
    INT16 = 8
    LO16 = 9
    INT32_ALL = 10
    UINT8 = 11
    INT32_SM = 12
    INT8_COMP = 13
    LO16_ONLY = 14
    HI16_ONLY = 15


class LoadImmMod0(IntEnum):
    """What SFPLOADI makes of its 16-bit immediate."""

    FLOATB = 0
    FLOATA = 1
    USHORT = 2
    SHORT = 4
    UPPER = 8
    LOWER = 10


class CastMod1(IntEnum):
    """The conversion an SFPCAST does."""

    SM32_TO_FP32_RNE = 0
    SM32_TO_FP32_STOCH = 1
    SM32_TO_INT32 = 2
    INT32_TO_SM32 = 3
    FP32_TO_SM32_RNE = 4
    FP32_TO_SM32_STOCH = 5


class StochRndMod1(IntEnum):
    """The narrowing an SFPSTOCHRND does, across its three flavours."""

    FP32_TO_FP16A = 0
    FP32_TO_FP16B = 1
    FP32_TO_UINT8 = 2
    FP32_TO_INT8 = 3
    INT32_TO_UINT8 = 4
    INT32_TO_INT8 = 5
    FP32_TO_UINT16 = 6
    FP32_TO_INT16 = 7


class RoundingMode(IntEnum):
    """SFPSTOCHRND's rounding. Stochastic needs the PRNG, which is not modelled."""

    NEAREST = 0
    STOCH = 1
    ZERO = 2


class NonlinearMod1(IntEnum):
    """The function an SFPNONLINEAR approximates."""

    RECIP = 0
    NEG_RECIP = 1
    RELU = 2
    SQRT = 3
    EXP = 4
    TANH = 5


class AbsMod1(IntEnum):
    """Whether SFPABS reads its lanes as two's complement or as fp32."""

    INT = 0
    FLOAT = 1


class GtMod1(IntFlag):
    """What an SFPGT writes with its comparison."""

    SET_CC = 1
    MUTATE_STACK = 2
    MUTATE_OR = 4
    SET_VD = 8


class MovMod1(IntFlag):
    """SFPMOV's modifiers."""

    NEGATE = 1
    ALL_LANES_ENABLED = 2
    FROM_SPECIAL = 8


class EnccMod1(IntFlag):
    """SFPENCC's modifiers."""

    EC = 1
    EI = 2
    RI = 8


class ConfigMod1(IntFlag):
    """SFPCONFIG's modifiers. A bitwise XOR is BITWISE_OR | BITWISE_AND."""

    IMM16_IS_VALUE = 1
    BITWISE_OR = 2
    BITWISE_AND = 4
    IMM16_IS_LANE_MASK = 8


class LaneConfigBit(IntEnum):
    """Bit positions in LaneConfig."""

    ENABLE_FP16A_INF = 0
    DISABLE_BACKDOOR_LOAD = 1
    ENABLE_DEST_INDEX = 2
    CAPTURE_DEFAULT_DEST_INDEX = 3
    BLOCK_DEST_WR_FROM_SFPU = 4
    BLOCK_SFPU_RD_FROM_DEST = 5
    DEST_RD_COL_EXCHANGE = 6
    DEST_WR_COL_EXCHANGE = 7
    ROW_MASK = 12


# The 32-bit modes, which address Dst32b rows and touch a low cell too.
_32_BIT_MODES = frozenset({Mod0.FP32, Mod0.INT32})
_MODELLED_MODES = frozenset(
    {
        Mod0.BF16,
        Mod0.FP32,
        Mod0.INT32,
        Mod0.INT8,
        Mod0.UINT8,
        Mod0.INT16,
        Mod0.UINT16,
    }
)


def _f32_bits(value: float) -> int:
    return int(torch.tensor(value, dtype=torch.float32).view(torch.int32)) & _MASK32


# LReg[11] to LReg[14] after reset, which are also the SFPCONFIG defaults.
_CONFIG_DEFAULTS = {11: 0xBF800000, 12: 0x3B000000, 13: 0xBF2CC4C7, 14: 0xBEB08FF9}


def _pow2(shift: torch.Tensor) -> torch.Tensor:
    """2**shift, for a tensor of shifts."""
    return torch.ones_like(shift) << shift


def adj32(row: torch.Tensor) -> torch.Tensor:
    """The 16-bit row holding the high half of Dst32b row `row`, on Quasar."""
    return ((row & 0x100) << 1) | (row & 0xFF)


def adj32_low(row: torch.Tensor) -> torch.Tensor:
    """The 16-bit row holding the low half, 256 rows on."""
    return adj32(row) + 256


def dst_decode_bf16(x: torch.Tensor) -> torch.Tensor:
    """DstDecodeBF16: a Dst cell's Sign,Man(7b),Exp(8b) to BF16 bits."""
    return (x & 0x8000) | ((x & 0xFF) << 7) | ((x >> 8) & 0x7F)


def dst_encode_bf16(x: torch.Tensor) -> torch.Tensor:
    """DstEncodeBF16: BF16 bits to a Dst cell's Sign,Man(7b),Exp(8b)."""
    return (x & 0x8000) | ((x & 0x7F) << 8) | ((x >> 7) & 0xFF)


def quasar_to_fp32(x: torch.Tensor) -> torch.Tensor:
    """QuasarToFP32: denormals flush to signed zero, NaNs take one mantissa."""
    exp = x & 0x7F800000
    man = x & 0x7FFFFF
    man = torch.where(exp == 0, 0, man)
    man = torch.where((exp == 0x7F800000) & (man != 0), 0x400000, man)
    return (x & _SIGN) | exp | man


def _signed32(x: torch.Tensor) -> torch.Tensor:
    """The two's-complement value of 32-bit patterns."""
    return x - ((x & _SIGN) << 1)


def _bit_length(x: torch.Tensor) -> torch.Tensor:
    """Bits needed for each non-negative integer below 2**53, 0 for 0."""
    _, exponent = torch.frexp(x.to(torch.float64))
    return exponent.to(torch.int64)


class DstBits:
    """``DstBits[1024][16]``: the 16-bit cells Dst stores, in bank 0.

    A Dst32b datum is two cells, the high one at ``adj32(row)`` encoded as
    DstEncodeBF16 does and the low one 256 rows on. The cells start at zero
    where the hardware has no reset value.

    The golden's other units keep Dest as values, so `write_values` and
    `read_values` translate at the boundary, laying a tile out as the unpacker
    or the FPU leaves it and reading it back as the packer does.
    """

    ROWS = 1024
    COLUMNS = 16

    def __init__(self) -> None:
        self.bits = torch.zeros((self.ROWS, self.COLUMNS), dtype=torch.int64)

    @classmethod
    def _rows(cls, count: int) -> torch.Tensor:
        if count % cls.COLUMNS:
            raise ValueError(
                f"{count} datums is not a whole number of {cls.COLUMNS}-wide "
                f"Dst rows"
            )
        return torch.arange(count // cls.COLUMNS)

    def write_values(self, values: torch.Tensor, dest_format: DataFormat) -> None:
        """Lay a tile of Dest values into the cells from row 0.

        Int32 is two's complement, Int16 and Int8 are sign-magnitude, Int8 and
        UInt8 sit in an FP16 cell with exponent 16, and the rest are raw bits.
        """
        flat = values.reshape(-1)
        rows = self._rows(flat.numel())
        if dest_format in (DataFormat.Float32, DataFormat.Int32):
            if dest_format == DataFormat.Float32:
                word = flat.to(torch.float32).contiguous().view(torch.int32)
            else:
                word = flat
            word = (word.to(torch.int64) & _MASK32).reshape(-1, self.COLUMNS)
            self.bits[adj32(rows)] = dst_encode_bf16(word >> 16)
            self.bits[adj32_low(rows)] = word & 0xFFFF
            return
        if dest_format == DataFormat.Float16_b:
            bf16 = flat.to(torch.bfloat16).contiguous().view(torch.int16)
            cell = dst_encode_bf16(bf16.to(torch.int64) & 0xFFFF)
        else:
            value = flat.to(torch.int64)
            magnitude = value.abs()
            negative = (value < 0).to(torch.int64) << 15
            if dest_format == DataFormat.Int16:
                cell = negative | (magnitude & 0x7FFF)
            elif dest_format == DataFormat.UInt16:
                cell = value & 0xFFFF
            elif dest_format == DataFormat.Int8:
                magnitude = magnitude & 0x3FF
                cell = negative | (magnitude << 5) | torch.where(magnitude != 0, 16, 0)
            elif dest_format == DataFormat.UInt8:
                magnitude = value & 0xFF
                cell = (magnitude << 5) | torch.where(magnitude != 0, 16, 0)
            else:
                raise ValueError(f"a {dest_format} Dest is not modelled in Dst cells")
        self.bits[rows] = cell.reshape(-1, self.COLUMNS)

    def read_values(
        self,
        dest_format: DataFormat,
        count: int,
        *,
        sign_magnitude: bool = False,
    ) -> torch.Tensor:
        """The first `count` datums from row 0, as Dest values of `dest_format`.

        With `sign_magnitude`, an Int32 word reads as a sign and a 31-bit
        magnitude, which is how the packer narrows it to an 8-bit integer.
        """
        rows = self._rows(count)
        if dest_format in (DataFormat.Float32, DataFormat.Int32):
            high = dst_decode_bf16(self.bits[adj32(rows)])
            word = ((high << 16) | self.bits[adj32_low(rows)]).reshape(-1)
            if dest_format == DataFormat.Float32:
                return _signed32(word).to(torch.int32).view(torch.float32)
            if sign_magnitude:
                magnitude = word & _MAG
                return torch.where((word & _SIGN) != 0, -magnitude, magnitude).to(
                    torch.int32
                )
            return _signed32(word).to(torch.int32)
        cell = self.bits[rows].reshape(-1)
        if dest_format == DataFormat.Float16_b:
            bf16 = dst_decode_bf16(cell)
            return (bf16 - ((bf16 & 0x8000) << 1)).to(torch.int16).view(torch.bfloat16)
        negative = (cell & 0x8000) != 0
        if dest_format == DataFormat.Int16:
            value = torch.where(negative, -(cell & 0x7FFF), cell & 0x7FFF)
        elif dest_format == DataFormat.UInt16:
            value = cell
        elif dest_format == DataFormat.Int8:
            magnitude = (cell >> 5) & 0x3FF
            if bool((magnitude > 127).any()):
                raise ValueError(
                    "an Int8 Dest cell holds a magnitude above 127, and how the "
                    "packer reads one is not modelled"
                )
            value = torch.where(negative, -magnitude, magnitude)
        elif dest_format == DataFormat.UInt8:
            value = (cell >> 5) & 0xFF
        else:
            raise ValueError(f"a {dest_format} Dest is not modelled in Dst cells")
        return value.to(format_dict[dest_format])


class VectorUnit:
    """The Vector Unit's state, with its instructions as methods.

    The state is LReg[17][32], the per-lane flags and LaneConfig. The flag
    stack, the PRNG and LoadMacroConfig are not modelled, and an instruction
    that would use them raises.

    Every tensor has a leading dimension of `passes`: pass p is the unit as
    the kernel's loop finds it on its p-th trip, with its own Dst address. That
    is exact only for a loop body that carries nothing from one trip to the
    next and whose trips touch disjoint Dst cells, which the op that builds
    the unit has to ensure.

    Instruction arguments follow the ``TT_SFP*`` macros of the ISA, in order.
    """

    def __init__(self, dst: DstBits, passes: int) -> None:
        self.dst = dst
        self.passes = passes
        shape = (passes, LANES)
        self.lreg = torch.zeros((17,) + shape, dtype=torch.int64)
        self.lreg[8] = _f32_bits(0.8373)
        self.lreg[10] = _f32_bits(1.0)
        for vd, bits in _CONFIG_DEFAULTS.items():
            self.lreg[vd] = bits
        self.lreg[15] = _LANE * 2
        self.lane_flags = torch.zeros(shape, dtype=torch.bool)
        self.use_lane_flags = torch.zeros(shape, dtype=torch.bool)
        self.lane_config = torch.zeros(shape, dtype=torch.int64)

    # ------------------------------------------------------------------
    # Lane predication
    # ------------------------------------------------------------------

    def _config_bit(self, bit: LaneConfigBit) -> torch.Tensor:
        """Each lane's LaneConfig bit, read from ``LaneConfig[Lane & 7]``."""
        return ((self.lane_config[:, _LANE & 7] >> bit) & 1).bool()

    def lane_enabled(self) -> torch.Tensor:
        """IsLaneEnabled, for every pass and lane."""
        row_mask = self.lane_config[:, _LANE & 7] >> LaneConfigBit.ROW_MASK
        masked = ((row_mask >> (_LANE // 8)) & 1).bool()
        return ~masked & (~self.use_lane_flags | self.lane_flags)

    def _check_backdoor(self, vd: int, name: str) -> None:
        """A VD of 12 or more writes LoadMacroConfig unless the backdoor is off."""
        disabled = self._config_bit(LaneConfigBit.DISABLE_BACKDOOR_LOAD)
        if vd >= 12 and not bool(disabled.all()):
            raise ValueError(
                f"{name} with VD={vd} writes LoadMacroConfig while "
                f"DISABLE_BACKDOOR_LOAD is clear, which is not modelled"
            )

    def _write(self, vd: int, value: torch.Tensor, lanes: torch.Tensor) -> None:
        """LReg[VD] = `value` in `lanes`, if VD is writable (below 8)."""
        if vd < 8:
            self.lreg[vd] = torch.where(lanes, value & _MASK32, self.lreg[vd])

    # ------------------------------------------------------------------
    # Dst access
    # ------------------------------------------------------------------

    def _cells(self, addr: torch.Tensor, exchange: LaneConfigBit):
        """The Dst row and column each lane of each pass reaches at `addr`."""
        addr = addr.reshape(-1, 1)
        rows = (addr & ~3) + _LANE // 8
        odd = ((addr >> 1) & 1).bool() != self._config_bit(exchange)
        columns = (_LANE & 7) * 2 + odd.to(torch.int64)
        return rows, columns

    def _check_access(self, mode: Mod0, addr: torch.Tensor, name: str) -> Mod0:
        mode = Mod0(mode)
        if mode not in _MODELLED_MODES:
            raise ValueError(f"{name} in mode {mode.name} is not modelled")
        if addr.numel() != self.passes:
            raise ValueError(
                f"{name} needs one address per pass, {self.passes}, got "
                f"{addr.numel()}"
            )
        if mode in _32_BIT_MODES and bool((addr >= 512).any()):
            raise ValueError(f"{name} past Dst32b row 511 is undefined")
        return mode

    def sfpload(self, vd: int, mod0: Mod0, addr: torch.Tensor) -> None:
        """SFPLOAD from Dst, each pass at its own address.

        `addr` is the whole 10-bit address, the immediate plus the RWC and the
        base offsets, which the op works out. Bank 0 is the only bank.
        """
        mode = self._check_access(mod0, addr, "SFPLOAD")
        if bool(self._config_bit(LaneConfigBit.ENABLE_DEST_INDEX).any()):
            raise ValueError("SFPLOAD with ENABLE_DEST_INDEX is not modelled")
        is_32_bit = mode in _32_BIT_MODES
        rows, columns = self._cells(addr, LaneConfigBit.DEST_RD_COL_EXCHANGE)
        hi = self.dst.bits[adj32(rows) if is_32_bit else rows, columns]
        if is_32_bit:
            lo = self.dst.bits[adj32_low(rows), columns]
            datum = (dst_decode_bf16(hi) << 16) | lo
        elif mode == Mod0.BF16:
            datum = dst_decode_bf16(hi) << 16
        elif mode == Mod0.INT8:
            datum = ((hi >> 15) << 31) | ((hi >> 5) & 0x7F)
        elif mode == Mod0.UINT8:
            datum = (hi >> 5) & 0xFF
        elif mode == Mod0.INT16:
            datum = ((hi >> 15) << 31) | (hi & 0x7FFF)
        else:
            datum = hi
        blocked = self._config_bit(LaneConfigBit.BLOCK_SFPU_RD_FROM_DEST)
        self._write(vd, datum, self.lane_enabled() & ~blocked)

    def sfpstore(self, vd: int, mod0: Mod0, addr: torch.Tensor) -> None:
        """SFPSTORE to Dst, each pass at its own address.

        DstRowValid and the bank's format record are not modelled, as nothing
        modelled reads them.
        """
        mode = self._check_access(mod0, addr, "SFPSTORE")
        self._check_backdoor(vd, "SFPSTORE")
        is_32_bit = mode in _32_BIT_MODES
        datum = self.lreg[vd]
        lo = None
        if mode == Mod0.FP32:
            fp32 = quasar_to_fp32(datum)
            hi, lo = dst_encode_bf16(fp32 >> 16), fp32 & 0xFFFF
        elif mode == Mod0.INT32:
            hi, lo = dst_encode_bf16(datum >> 16), datum & 0xFFFF
        elif mode == Mod0.BF16:
            hi = dst_encode_bf16(quasar_to_fp32(datum) >> 16)
        elif mode == Mod0.INT8:
            magnitude = datum & 0x7F
            hi = (
                ((datum >> 31) << 15)
                | (magnitude << 5)
                | torch.where(magnitude != 0, 16, 0)
            )
        elif mode == Mod0.UINT8:
            magnitude = datum & 0xFF
            hi = (magnitude << 5) | torch.where(magnitude != 0, 16, 0)
        elif mode == Mod0.INT16:
            hi = ((datum >> 31) << 15) | (datum & 0x7FFF)
        else:
            hi = datum & 0xFFFF
        rows, columns = self._cells(addr, LaneConfigBit.DEST_WR_COL_EXCHANGE)
        blocked = self._config_bit(LaneConfigBit.BLOCK_DEST_WR_FROM_SFPU)
        lanes = self.lane_enabled() & ~blocked
        hi_rows = adj32(rows) if is_32_bit else rows
        self.dst.bits[hi_rows[lanes], columns[lanes]] = hi[lanes]
        if lo is not None:
            self.dst.bits[adj32_low(rows)[lanes], columns[lanes]] = lo[lanes]

    # ------------------------------------------------------------------
    # Immediates and configuration
    # ------------------------------------------------------------------

    def sfploadi(self, vd: int, mod0: LoadImmMod0, imm16: int) -> None:
        """SFPLOADI. A VD of 8 or more writes nothing."""
        mode = LoadImmMod0(mod0)
        if vd >= 8:
            return
        imm = imm16 & 0xFFFF
        old = self.lreg[vd]
        if mode == LoadImmMod0.FLOATB:
            value = torch.full_like(old, imm << 16)
        elif mode == LoadImmMod0.FLOATA:
            sign, exp, man = imm >> 15, (imm >> 10) & 0x1F, imm & 0x3FF
            if exp != 0:
                exp += 112
            value = torch.full_like(old, (sign << 31) | (exp << 23) | (man << 13))
        elif mode == LoadImmMod0.USHORT:
            value = torch.full_like(old, imm)
        elif mode == LoadImmMod0.SHORT:
            value = torch.full_like(old, (imm - ((imm & 0x8000) << 1)) & _MASK32)
        elif mode == LoadImmMod0.UPPER:
            value = (imm << 16) | (old & 0xFFFF)
        else:
            value = (old & 0xFFFF0000) | imm
        self._write(vd, value, self.lane_enabled())

    def sfpconfig(self, imm16: int, vd: int, mod1: ConfigMod1) -> None:
        """SFPCONFIG of LReg[11] to LReg[14], or of LaneConfig.

        Lane i takes lane ``i & 7`` of LReg[0] and the flags of lane ``i & 7``,
        so every group of 8 lanes is written alike.
        """
        mod1 = int(mod1)
        if (mod1 & 6) and 9 <= vd <= 14:
            raise ValueError(f"SFPCONFIG of VD={vd} with mod1={mod1} is unsupported")
        if not 11 <= vd <= 15:
            raise ValueError(f"SFPCONFIG of VD={vd} is not modelled")
        source = _LANE & 7
        lanes = ~(self.use_lane_flags[:, source] & ~self.lane_flags[:, source])
        if mod1 & ConfigMod1.IMM16_IS_LANE_MASK:
            lane_mask = (torch.full_like(source, imm16) >> (source * 2)) & 1
            lanes = lanes & lane_mask.bool()
        from_lreg0 = self.lreg[0][:, source]
        if vd <= 14:
            if mod1 & ConfigMod1.IMM16_IS_VALUE:
                value = torch.full_like(from_lreg0, _CONFIG_DEFAULTS[vd])
            else:
                value = from_lreg0
            self.lreg[vd] = torch.where(lanes, value, self.lreg[vd])
            return
        original = self.lane_config
        if mod1 & ConfigMod1.IMM16_IS_VALUE:
            value = torch.full_like(original, imm16 & 0xFFFF)
        else:
            value = from_lreg0 & 0x3FFFF
        operation = mod1 & 6
        if operation == 0:
            new = value
        elif operation == ConfigMod1.BITWISE_OR:
            new = original | value
        elif operation == ConfigMod1.BITWISE_AND:
            new = original & value
        else:
            new = original ^ value
        if mod1 & ConfigMod1.IMM16_IS_VALUE:
            # Imm16 reaches only the low 16 bits, so the high ones are kept.
            new = new | (original & ~0xFFFF)
        self.lane_config = torch.where(lanes, new, original)

    def sfpencc(self, imm12: int, mod1: EnccMod1) -> None:
        """SFPENCC, in Quasar's two-operand form: set or flip whether lanes
        follow their flags, then set every lane's flag."""
        mod1 = int(mod1)
        if (mod1 & 4) or (mod1 & 3) == 3 or imm12 > 3:
            raise ValueError(f"SFPENCC({imm12}, {mod1}) is not modelled")
        if mod1 & EnccMod1.EI:
            self.use_lane_flags = torch.full_like(self.use_lane_flags, bool(imm12 & 1))
        elif mod1 & EnccMod1.EC:
            self.use_lane_flags = ~self.use_lane_flags
        flag = bool(imm12 & 2) if mod1 & EnccMod1.RI else True
        self.lane_flags = torch.full_like(self.lane_flags, flag)

    # ------------------------------------------------------------------
    # Moves and comparisons
    # ------------------------------------------------------------------

    def sfpmov(self, vc: int, vd: int, mod1: MovMod1) -> None:
        """SFPMOV from another LReg, optionally negated or into every lane."""
        mod1 = int(mod1)
        if mod1 & 4 or mod1 & MovMod1.FROM_SPECIAL:
            raise ValueError(f"SFPMOV with mod1={mod1} is not modelled")
        self._check_backdoor(vd, "SFPMOV")
        value = self.lreg[vc]
        if mod1 & MovMod1.NEGATE:
            value = value ^ _SIGN
        lanes = self.lane_enabled()
        if mod1 == MovMod1.ALL_LANES_ENABLED:
            lanes = torch.ones_like(lanes)
        self._write(vd, value, lanes)

    def sfpabs(self, vc: int, vd: int, mod1: AbsMod1) -> None:
        """SFPABS, of fp32 or of two's complement, which saturates -2**31."""
        mode = AbsMod1(mod1)
        x = self.lreg[vc]
        negative = x >= _SIGN
        if mode == AbsMod1.FLOAT:
            # A negative NaN keeps its sign.
            value = torch.where(negative & (x <= 0xFF800000), x & _MAG, x)
        else:
            value = torch.where(negative, (-x) & _MASK32, x)
            value = torch.where(x == _SIGN, _MAG, value)
        self._write(vd, value, self.lane_enabled())

    def sfpgt(self, fp32: bool, vc: int, vd: int, mod1: GtMod1) -> None:
        """SFPGT: whether LReg[VC] is smaller than LReg[VD], as Quasar compares."""
        mod1 = int(mod1)
        if mod1 & GtMod1.MUTATE_STACK:
            raise ValueError("SFPGT on the flag stack is not modelled")
        self._check_backdoor(vd, "SFPGT")
        c, d = self.lreg[vc], self.lreg[vd]
        if fp32:
            # A NaN is unordered, -0 equals +0, the rest order as sign-magnitude.
            unordered = ((c & _MAG) > 0x7F800000) | ((d & _MAG) > 0x7F800000)
            both_zero = ((c | d) & _MAG) == 0
            c_order = _signed32(torch.where((c & _SIGN) != 0, c ^ _MAG, c))
            d_order = _signed32(torch.where((d & _SIGN) != 0, d ^ _MAG, d))
            smaller = ~unordered & ~both_zero & (c_order < d_order)
        else:
            smaller = _signed32(c) < _signed32(d)
        lanes = self.lane_enabled()
        if mod1 & GtMod1.SET_VD:
            self._write(vd, torch.where(smaller, _MASK32, 0), lanes)
        if mod1 & GtMod1.SET_CC:
            self.lane_flags = torch.where(lanes, smaller, self.lane_flags)

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def sfpnonlinear(self, vc: int, vd: int, mod1: NonlinearMod1) -> None:
        """SFPNONLINEAR. Only the ReLU is modelled, which a negative NaN passes."""
        mode = NonlinearMod1(mod1)
        if mode != NonlinearMod1.RELU:
            raise ValueError(f"SFPNONLINEAR {mode.name} is not modelled")
        x = self.lreg[vc]
        is_nan = (((x >> 23) & 0xFF) == 0xFF) & ((x & 0x7FFFFF) != 0)
        value = torch.where(((x & _SIGN) != 0) & ~is_nan, 0, x)
        self._write(vd, value, self.lane_enabled())

    def sfpcast(self, vc: int, vd: int, mod1: CastMod1) -> None:
        """SFPCAST between sign-magnitude, two's complement and fp32."""
        mod1 = int(mod1)
        if mod1 & 8 or (mod1 & 6) == 6:
            raise ValueError(f"SFPCAST with mod1={mod1} is not modelled")
        mode = CastMod1(mod1)
        if mode in (CastMod1.SM32_TO_FP32_STOCH, CastMod1.FP32_TO_SM32_STOCH):
            raise ValueError("a stochastic SFPCAST needs the PRNG, not modelled")
        self._check_backdoor(vd, "SFPCAST")
        c = self.lreg[vc]
        sign = c & _SIGN
        magnitude = c & _MAG
        if mode == CastMod1.SM32_TO_FP32_RNE:
            zeros = torch.where(magnitude != 0, 32 - _bit_length(magnitude), 157)
            norm = (magnitude << (zeros & 31)) & _MASK32
            d = sign + ((157 - zeros) << 23) + (norm >> 8)
            round_up = ((norm & 0x80) != 0) & ((norm & 0x17F) != 0)
            d = d + round_up.to(torch.int64)
        elif mode == CastMod1.SM32_TO_INT32:
            # -0 becomes 0.
            d = torch.where(sign != 0, -magnitude, magnitude)
        elif mode == CastMod1.INT32_TO_SM32:
            # -2**31 becomes -(2**31 - 1).
            d = torch.where(sign != 0, sign | ((-c) & _MASK32), c)
            d = torch.where(c == _SIGN, _MASK32, d)
        else:
            exp = (c >> 23) & 0xFF
            # The magnitude as 31.8 fixed point, then rounded to an integer.
            fix = ((0x800000 | (c & 0x7FFFFF)) << (exp - 120).clamp(0, 37)) >> 22
            round_up = ((fix & 0x80) != 0) & ((fix & 0x17F) != 0)
            rounded = ((fix >> 8) + round_up.to(torch.int64)) & _MASK32
            rounded = torch.where(exp < 120, 0, rounded)
            # Saturates, infinities and NaNs included. The sign is kept.
            rounded = torch.where(exp > 157, _MAG, rounded)
            d = sign | rounded
        self._write(vd, d, self.lane_enabled())

    def sfpstochrnd(
        self,
        rounding_mode: RoundingMode,
        imm5: int,
        vb: int,
        vc: int,
        vd: int,
        mod1: StochRndMod1,
        *,
        use_imm5: bool = False,
    ) -> None:
        """SFP_STOCH_RND, all three flavours, with deterministic rounding.

        `use_imm5` is bit 3 of the instruction's Mod1 field. It makes the
        integer flavour shift by `imm5` rather than by LReg[VB].
        """
        rounding = RoundingMode(rounding_mode)
        if rounding not in (RoundingMode.NEAREST, RoundingMode.ZERO):
            raise ValueError("a stochastic SFPSTOCHRND needs the PRNG, not modelled")
        mode = StochRndMod1(mod1)
        self._check_backdoor(vd, "SFPSTOCHRND")
        c = self.lreg[vc]
        nearest = rounding == RoundingMode.NEAREST
        if mode in (StochRndMod1.FP32_TO_FP16A, StochRndMod1.FP32_TO_FP16B):
            discard = 13 if mode == StochRndMod1.FP32_TO_FP16A else 16
            value = _round_float(c, discard, nearest)
        elif mode in (StochRndMod1.INT32_TO_UINT8, StochRndMod1.INT32_TO_INT8):
            if use_imm5:
                shift = torch.full_like(c, imm5 & 31)
            else:
                shift = self.lreg[vb] & 31
            value = _round_int(c, shift, mode == StochRndMod1.INT32_TO_INT8, nearest)
        else:
            value = _float_to_int(c, mode, nearest)
        self._write(vd, value, self.lane_enabled())


def _round_float(c: torch.Tensor, discard: int, nearest: bool) -> torch.Tensor:
    """SFPSTOCHRND of fp32 to FP16A or FP16B precision, still as fp32."""
    sign = c & _SIGN
    exp = (c >> 23) & 0xFF
    man = c & 0x7FFFFF
    # A denormal or zero has no hidden bit.
    magnitude = man | torch.where(exp != 0, 0x800000, 0)
    discarded = magnitude & ((1 << discard) - 1)
    half = 1 << (discard - 1)
    if nearest:
        odd = ((magnitude >> discard) & 1) != 0
        round_up = (discarded > half) | ((discarded == half) & odd)
    else:
        round_up = torch.zeros_like(c, dtype=torch.bool)
    kept = ((exp << 24) | magnitude) - discarded
    kept = kept + torch.where(round_up, 1 << discard, 0)
    kept_exp = kept >> 24
    value = torch.where(
        kept_exp == 255,
        sign | 0x7F800000,
        sign | (kept_exp << 23) | (kept & 0x7FFFFF),
    )
    # Zero of the same sign, or the smallest normal if rounding carried.
    value = torch.where(exp == 0, sign | (kept & 0x800000), value)
    special = sign | 0x7F800000 | torch.where(man != 0, 0x400000, 0)
    return torch.where(exp == 255, special, value)


# Whether the result keeps the sign, and its largest magnitude.
_FLOAT_TO_INT = {
    StochRndMod1.FP32_TO_INT8: (True, 127),
    StochRndMod1.FP32_TO_UINT8: (False, 255),
    StochRndMod1.FP32_TO_INT16: (True, 32767),
    StochRndMod1.FP32_TO_UINT16: (False, 65535),
}


def _float_to_int(c: torch.Tensor, mode: StochRndMod1, nearest: bool) -> torch.Tensor:
    """SFPSTOCHRND of fp32 to a bounded sign-magnitude integer, on Quasar.

    The sign is kept whatever the magnitude, zero included.
    """
    keep_sign, max_magnitude = _FLOAT_TO_INT[mode]
    sign = c & _SIGN if keep_sign else torch.zeros_like(c)
    exp = ((c >> 23) & 0xFF) - 127
    man = c & 0x7FFFFF
    value = 0x800000 | man
    # 8 to 24 fraction bits in the range that rounds, clamped outside it.
    shift = (23 - exp).clamp(1, 24)
    remainder = value & (_pow2(shift) - 1)
    magnitude = value >> shift
    if nearest:
        half = _pow2(shift - 1)
        odd = (magnitude & 1) != 0
        round_up = (remainder > half) | ((remainder == half) & odd)
        magnitude = magnitude + round_up.to(torch.int64)
    magnitude = magnitude.clamp(max=max_magnitude)
    saturates_from = 16 if max_magnitude > 255 else 8
    magnitude = torch.where(exp >= saturates_from, max_magnitude, magnitude)
    magnitude = torch.where(exp < -1, 0, magnitude)
    # Infinity becomes the largest magnitude, NaN becomes zero.
    special = torch.where(man != 0, 0, max_magnitude)
    magnitude = torch.where(exp == 128, special, magnitude)
    return sign + magnitude


def _round_int(
    c: torch.Tensor, shift: torch.Tensor, keeps_sign: bool, nearest: bool
) -> torch.Tensor:
    """SFPSTOCHRND of a sign-magnitude int32, shifted right and narrowed to 8
    bits. With a shift of 31 the tie-breaking bit is the sign."""
    magnitude_in = c & _MAG
    remainder = magnitude_in & (_pow2(shift) - 1)
    magnitude = magnitude_in >> shift
    if nearest:
        half = _pow2((shift - 1).clamp(min=0))
        odd = ((c >> shift) & 1) != 0
        round_up = (shift != 0) & ((remainder > half) | ((remainder == half) & odd))
        magnitude = magnitude + round_up.to(torch.int64)
    if keeps_sign:
        return (c & _SIGN) + magnitude.clamp(max=127)
    return magnitude.clamp(max=255)


class Sfpu:
    """The architecture's Vector Unit: a fresh Dst and unit per op run."""

    @staticmethod
    def dst() -> DstBits:
        """A Dst with every cell zero."""
        return DstBits()

    @staticmethod
    def vector_unit(dst: DstBits, passes: int) -> VectorUnit:
        """A unit in its reset state, run as `passes` trips of a loop."""
        return VectorUnit(dst, passes)
