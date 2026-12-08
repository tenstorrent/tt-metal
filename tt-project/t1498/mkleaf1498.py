"""Task 1498: write the row-parallel to_out weights of the SET arm from the UNSET (col-parallel) Flash leaf, on CPU.

Both arms then read the same bf16 values: only the split differs (col: the output dim over the 4 TP rows; row: the
input dim). Stored weights are (in, out) = (7168, 5376), replicated over the 8 SP columns.

  mkleaf1498.py prove <src leaf> <tmp dir>      round trip of one real col file (to_out) and one real row file (ff2)
  mkleaf1498.py write <src leaf> <dst leaf>     the 47 files, each read back and compared with the source values
"""
import hashlib
import sys
from pathlib import Path

import torch

import ttnn

MESH = ttnn.MeshShape(4, 8)
ROWS, COLS = 4, 8
BLOCKS = 47


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def compose(path, dim):
    """The whole (in, out) weight of a file split on `dim` over the TP rows; replicas must agree."""
    t = ttnn.load_tensor(str(path), device=None)
    placements = t.tensor_topology().placements()
    assert str(placements) == f"[PlacementShard({dim}), PlacementReplicate()]", (path, placements)
    shards = [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]
    assert len(shards) == ROWS * COLS
    for r in range(ROWS):
        assert torch.equal(shards[r * COLS], shards[r * COLS + COLS - 1]), "replicas differ"
    return torch.cat([shards[r * COLS] for r in range(ROWS)], dim=dim)


def write(weight, path, dim):
    mapper = ttnn.create_mesh_mapper(MESH, ttnn.MeshMapperConfig([ttnn.PlacementShard(dim), ttnn.PlacementReplicate()]))
    t = ttnn.from_torch(weight, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    ttnn.dump_tensor(str(path), t, mode=ttnn.DumpTensorMode.LOCAL)


def main():
    mode, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    dst.mkdir(parents=True, exist_ok=True)
    if mode == "prove":
        ok = True
        for name, dim in (("transformer_blocks.0.attn.to_out.weight", 1), ("transformer_blocks.0.ff.ff2.weight", 0)):
            w = compose(src / f"{name}.tensorbin", dim)
            out = dst / f"prove.{name}.tensorbin"
            write(w, out, dim)
            same = sha(out) == sha(src / f"{name}.tensorbin")
            ok &= same
            print(f"PROVE {name} split dim {dim} shape {tuple(w.shape)} bytes {out.stat().st_size} byte-identical {same}")
            out.unlink()
        sys.exit(0 if ok else 1)
    assert mode == "write"
    for n in range(BLOCKS):
        name = f"transformer_blocks.{n}.attn.to_out.weight.tensorbin"
        w = compose(src / name, 1)
        assert tuple(w.shape) == (7168, 5376), w.shape
        tmp = dst / f".{name}.tmp"
        write(w, tmp, 0)
        back = compose(tmp, 0)
        assert torch.equal(back, w), name
        t = ttnn.load_tensor(str(tmp), device=None)
        assert [tuple(s.shape) for s in ttnn.get_device_tensors(t)] == [(1792, 5376)] * (ROWS * COLS)
        tmp.rename(dst / name)
        print(f"WROTE {name} {(dst / name).stat().st_size} values equal", flush=True)
    print("DONE", BLOCKS)


main()
