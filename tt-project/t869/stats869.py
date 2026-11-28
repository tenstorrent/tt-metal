# stats869.py (task #869): host-only statistics of the masks the exabox driver times (no device, no ttnn).
#   python -I stats869.py <t840 masks dir (holds f243/)> <out.json>
import json
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch

import vsa869

GRID, PREFIX, S, HP, CORES, BPP = (72, 24, 42), (33, 810), 8, 14, 110, 4


def piece_stats(m, nb):
    """The driver's piece_stats on device 0: per core (flat (head, Q block) units split evenly) the share of the
    256-token K / V pieces some resident Q block keeps a block of, and the kept blocks per used piece."""
    m = torch.as_tensor(m)[0].reshape(HP * nb, S, nb).long()
    pieces = -(-nb // BPP)
    m = torch.nn.functional.pad(m, (0, pieces * BPP - nb)).view(HP * nb, S, pieces, BPP)
    per = -(-HP * nb // CORES)
    used, blocks, members = [], [], []
    for c in range(0, HP * nb, per):
        kept = m[c : c + per]
        any_piece = kept.sum((0, 3)) > 0
        used.append(float(any_piece.float().mean()))
        blocks.append(float(kept.sum()) / max(1, int(any_piece.sum())))
        members.append(float((kept.sum(3) > 0).sum()) / max(1, int(any_piece.sum())))
    head = float((m.view(HP, nb, S, pieces, BPP).sum((1, 4)) > 0).float().mean())
    return {
        "q_blocks_per_core": per,
        "pieces_used": round(statistics.mean(used), 4),
        "pieces_used_min": round(min(used), 4),
        "pieces_used_max": round(max(used), 4),
        "pieces_used_head": round(head, 4),
        "kept_blocks_per_used_piece": round(statistics.mean(blocks), 2),
        "members_per_used_piece": round(statistics.mean(members), 2),
    }


def main(masks, out):
    real = vsa869.load_dump(f"{masks}/f243/mask_sol_step5_layer24.npz")
    forced = vsa869.load_dump(f"{masks}/f243/mask_sol_tau100_step5_layer24.npz")
    nb_r = real.shape[2]
    lens = torch.zeros(S * nb_r, dtype=torch.long)
    lens[: 73419 // 64] = 64
    rows = {}

    def add(name, m, nb, valid):
        m = torch.as_tensor(m).bool()
        dens = float(m[..., valid].float().mean())
        need = m.flatten(1, 2).any(1)[:, valid].float().mean(1)  # per device: K blocks some head and Q block keeps
        rows[name] = {"nb": nb, "density": round(dens, 4), **piece_stats(m, nb), **vsa869.load_stats(m, S, nb),
                      "dev_blocks_needed_min": round(float(need.min()), 4), "dev_blocks_needed_mean": round(float(need.mean()), 4)}
        print(name, json.dumps(rows[name]), flush=True)

    valid_r = lens == 64
    add("raster sol:s5l24", real, nb_r, valid_r)
    add("raster sol:t100s5l24", forced, nb_r, valid_r)
    add("raster solsub0.1", vsa869.sol_subset(real, forced, 0.1, valid_r), nb_r, valid_r)
    counts = vsa869.prefix_blocks(PREFIX) + vsa869.cube_counts(GRID)
    nb = -(-len(counts) // S)
    valid = torch.zeros(S * nb, dtype=torch.bool)
    valid[: len(counts)] = True
    print("layout", json.dumps({"blocks": len(counts), "cubes": len(vsa869.cube_counts(GRID)), "nb": nb,
                                "rows_per_device": vsa869.rows_per_device(GRID, PREFIX, S),
                                "ragged": sum(c < 64 for c in counts), "tokens": sum(counts)}))
    for keep in (0.1, 0.2):
        for kind in ("sol", "near", "rand"):
            m = vsa869.build(kind, GRID, PREFIX, S, nb, dump=real, keep=keep)
            add(f"vsa{int(keep * 100)}:{kind}", m, nb, valid)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
