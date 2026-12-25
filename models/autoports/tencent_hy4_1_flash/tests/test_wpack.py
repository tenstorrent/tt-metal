"""wpack bytes against ttnn's own packer: real weights and edge values. Importing ttnn opens the boards: run via djob.sh.

Full tiles are compared byte for byte. ttnn.bfp_utils has no half-tile argument, so a 16x32 tile is compared with the top
half of the reference 32x32 tile (exponents of faces 0-1, then their mantissas); the half-tile layout on the device is
covered by the kernel tests that read these tiles.
"""
import glob, json, struct
import numpy as np
import ttnn
from models.autoports.tencent_hy4_1_flash.tt.weights.wpack import pack

S = glob.glob("/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/*/")[0]
REF = {"bfp8": (ttnn.bfp_utils.pack_bfp8 if hasattr(ttnn, "bfp_utils") else ttnn._ttnn.bfp_utils.pack_bfp8, 1088),
       "bfp4": (ttnn.bfp_utils.pack_bfp4 if hasattr(ttnn, "bfp_utils") else ttnn._ttnn.bfp_utils.pack_bfp4, 576)}  # fmt: skip


def tensor(name):
    f = S + json.load(open(S + "model.safetensors.index.json"))["weight_map"][name]
    with open(f, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        m = json.loads(h.read(n))[name]
    assert m["dtype"] == "BF16"
    return np.memmap(f, np.uint16, "r", 8 + n + m["data_offsets"][0], tuple(m["shape"]))


def reference(w, outs, ins, fmt):
    """[in, out] tiles in row-major tile order through ttnn's packer."""
    x = np.where((outs[:, None] < 0) | (ins[None] < 0), 0, w[np.maximum(outs, 0)][:, np.maximum(ins, 0)]).astype(np.uint32) << 16
    x = x.T.view(np.float32) if x.T.flags.c_contiguous else np.ascontiguousarray(x.T).view(np.float32)
    nr, nc = len(ins) // 32, len(outs) // 32
    tiles = np.ascontiguousarray(x.reshape(nr, 32, nc, 32).transpose(0, 2, 1, 3)).reshape(-1)
    fn, size = REF[fmt]
    return np.asarray(fn(tiles, row_major_input=True)).view(np.uint8).reshape(nr, nc, size)


def check(name, w, outs, ins):
    for fmt, mant in (("bfp8", 16), ("bfp4", 8)):
        ref, got = reference(w, outs, ins, fmt), pack(w, outs, ins, fmt)
        assert got.shape == ref.shape and (got == ref).all(), (name, fmt, int((got != ref).sum()))
        half = pack(w, outs, ins, fmt, th=16)[0::2]
        top = np.concatenate([ref[..., :32], ref[..., 64 : 64 + 32 * mant]], -1)
        assert (half == top).all(), (name, fmt, "half tile")
        print(f"PASS {name} {fmt}: {ref.size} bytes equal", flush=True)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    e = np.array(tensor("model.layers.2.mlp.experts.gate_up_proj")[7])
    check("expert gate_up, whole", e, np.arange(3072), np.arange(1536))
    # the interleaved gate | up columns of one bank, and shuffled indices with padding
    j = np.arange(96, 144)
    cols = np.concatenate([np.r_[j[k : k + 16], 1536 + j[k : k + 16]] for k in (0, 16, 32)])
    check("expert gate|up of a bank", e, cols, np.arange(1536))
    o, i = rng.permutation(3072)[:128], rng.permutation(1536)[:96]
    o[-20:], i[-5:] = -1, -1
    check("permuted, padded", e, o, i)
    check("q_b_proj", np.array(tensor("model.layers.2.self_attn.q_b_proj.weight")), np.arange(4096, 4096 + 256), np.arange(1024))
    # all finite bit patterns: zeros, denormals, extremes, ties (infinities and NaNs do not occur in the weights)
    v = np.arange(65536, dtype=np.uint16)
    v = v[(v >> 7 & 255) != 255]
    check("random finite bit patterns", rng.choice(v, (256, 256)), np.arange(256), np.arange(256))
    near = (rng.integers(0, 2, (256, 256)) << 15 | rng.integers(118, 128, (256, 256)) << 7 | rng.integers(0, 128, (256, 256))).astype(np.uint16)
    check("close exponents (ties)", near, np.arange(256), np.arange(256))
    print("ALL PASS")
