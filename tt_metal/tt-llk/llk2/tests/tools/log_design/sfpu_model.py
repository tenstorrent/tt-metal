"""Bit-exact numpy model of the Blackhole SFPU MAD (tt-isa-documentation TensixTile/TensixCoprocessor/VectorUnitMAD.md),
vectorised over uint32 arrays of FP32 bit patterns."""
import numpy as np

U32 = np.uint32


def f2b(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def b2f(b):
    return np.asarray(b, dtype=np.uint32).view(np.float32)


def _clz32(v):
    v = v.astype(np.uint64)
    out = np.full(v.shape, 32, dtype=np.int64)
    nz = v != 0
    out[nz] = 31 - np.floor(np.log2(v[nz].astype(np.float64))).astype(np.int64)
    # fix float log2 rounding for values near powers of two
    bad = nz & ((v >> (31 - out).clip(0, 31).astype(np.uint64)) != 1)
    while bad.any():
        out[bad] += np.where((v[bad] >> (31 - out[bad]).clip(0, 31).astype(np.uint64)) == 0, 1, -1)
        bad = nz & ((v >> (31 - out).clip(0, 31).astype(np.uint64)) != 1)
    return out


def mad(a, b, c):
    a = np.asarray(a, dtype=np.uint32).astype(np.int64)
    b = np.asarray(b, dtype=np.uint32).astype(np.int64)
    c = np.asarray(c, dtype=np.uint32).astype(np.int64)
    a, b, c = np.broadcast_arrays(a, b, c)
    ExpA = (a >> 23) & 0xFF
    ExpB = (b >> 23) & 0xFF
    ExpC = (c >> 23) & 0xFF
    AZero, BZero, CZero = ExpA == 0, ExpB == 0, ExpC == 0
    AInf = (a & 0x7FFFFFFF) == 0x7F800000
    BInf = (b & 0x7FFFFFFF) == 0x7F800000
    CInf = (c & 0x7FFFFFFF) == 0x7F800000
    ANaN = (a & 0x7FFFFFFF) > 0x7F800000
    BNaN = (b & 0x7FFFFFFF) > 0x7F800000
    CNaN = (c & 0x7FFFFFFF) > 0x7F800000
    MulSign = ((a ^ b) >> 31) & 1
    CSign = (c >> 31) & 1
    MulExpRaw = ExpA + ExpB - 127
    MulZero = AZero | BZero | (MulExpRaw < 0)
    MulExp = np.where(MulZero, 0, np.minimum(MulExpRaw, 255))
    MulNaN = ANaN | BNaN | (AZero & BInf) | (AInf & BZero)
    MulInf = AInf | BInf | (MulExp == 255)
    OppositeInf = (AInf | BInf) & CInf & (MulSign != CSign)
    MadNaN = MulNaN | CNaN | OppositeInf
    MadInf = ((MulInf & ~MulNaN) | CInf) & ~MadNaN
    InfSign = np.where(CInf, CSign, MulSign)
    ZeroRes = MulZero & CZero
    MaxExp = np.maximum(MulExp, ExpC)
    ShiftMul = MaxExp - MulExp
    ShiftC = MaxExp - ExpC
    MulShift = np.where(MulZero | (ShiftMul >= 32), 31, ShiftMul)
    CShift = np.where(ShiftC >= 32, 31, ShiftC)
    ManA = np.where(AZero, 0, 0x800000 | (a & 0x7FFFFF))
    ManB = np.where(BZero, 0, 0x800000 | (b & 0x7FFFFF))
    ManC = np.where(CZero, 0, 0x800000 | (c & 0x7FFFFF))
    Prod = ManA * ManB  # < 2^48 fits int64
    ProdCut = ((Prod >> 21) << 1) | ((Prod & 0x1FFFFF) != 0)
    PaddedC = ManC << 3
    AlignedMul = ProdCut >> MulShift
    AlignedC = PaddedC >> CShift
    AlignedMul = np.where(((ProdCut & ((1 << MulShift) - 1)) != 0) & (AlignedMul != 0), AlignedMul | 1, AlignedMul)
    AlignedC = np.where(((PaddedC & ((1 << CShift) - 1)) != 0) & (AlignedC != 0), AlignedC | 1, AlignedC)
    SignedMul = np.where(MulSign == 1, -AlignedMul, AlignedMul)
    SignedC = np.where(CSign == 1, -AlignedC, AlignedC)
    Sum = SignedMul + SignedC
    Negative = Sum < 0
    Magnitude = np.abs(Sum)
    ShiftL = np.where(Magnitude == 0, 0, _clz32(Magnitude) - 3)
    Subnormal = (MaxExp + 2) == ShiftL
    Norm = Magnitude << np.where(Subnormal, ShiftL - 1, ShiftL)
    RoundUp = ((Norm >> 4) & 1).astype(bool) & ((Norm & 0x2F) != 0)
    Rounded = (Norm >> 5) + RoundUp
    ExpCorr = MaxExp + 2 - ShiftL + ((Rounded >> np.where(Subnormal, 23, 24)) & 1)
    AddZero = Magnitude == 0
    Overflow = (ExpCorr >= 255) & ~AddZero & ~ZeroRes
    FinalExp = np.where((ExpCorr < 0) | AddZero | ZeroRes, 0, np.minimum(ExpCorr, 255))
    Exp = np.where(MadNaN | MadInf, 255, FinalExp)
    Man = np.where((FinalExp == 0) | MadInf | Overflow, 0, Rounded & 0x7FFFFF)
    Man = np.where(MadNaN, 0x400000, Man)
    Sign = np.where(MadNaN, 0, np.where(MadInf, InfSign, np.where(AddZero, MulSign & CSign, Negative.astype(np.int64))))
    return ((Sign << 31) | (Exp << 23) | Man).astype(np.uint32)


def fma_f(a, b, c):
    """MAD on float32 values (or arrays), returns float32."""
    return b2f(mad(f2b(a), f2b(b), f2b(c)))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    a = rng.standard_normal(100000).astype(np.float32)
    b = rng.standard_normal(100000).astype(np.float32)
    c = rng.standard_normal(100000).astype(np.float32)
    r = fma_f(a, b, c)
    ref = (a.astype(np.float64) * b + c).astype(np.float32)
    print("mismatch vs fp64-rounded fma:", np.count_nonzero(r != ref), "of", len(a))
    print("x*1+0 exact:", np.all(fma_f(a, np.float32(1), np.float32(0)) == a))
