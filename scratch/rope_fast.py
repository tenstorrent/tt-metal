import sys, time, torch
from models.tt_dit.pipelines.minimax_h3 import packing
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables

F, THETA, HEAD = int(sys.argv[1]) if len(sys.argv) > 1 else 20, 10000.0, 128


def reference(pos):
    cos, sin = packing.build_rope_tables(pos, rope_freq_dim=F, rope_theta=THETA)
    return prepare_rope_tables(cos, sin, HEAD)


def fast(pos):
    n = pos.shape[0]
    cols = []
    for axis in range(3):
        values, inverse = torch.unique(pos[:, axis], return_inverse=True)
        one = torch.zeros(values.shape[0], 3, dtype=pos.dtype)
        one[:, axis] = values
        cos, sin = reference(one)
        lo, hi = 2 * F * axis, 2 * F * (axis + 1)
        cols.append((cos[:, lo:hi], sin[:, lo:hi], inverse))
    pad = HEAD - 6 * F
    cos = torch.cat([c[i] for c, _, i in cols] + [torch.ones(n, pad)], dim=1)
    sin = torch.cat([s[i] for _, s, i in cols] + [torch.zeros(n, pad)], dim=1)
    return cos, sin


def layout_pos(tokens, rung, frames=243, h=768, w=1344):
    layout = packing.build_packed_sequence(
        torch.ones(tokens, dtype=torch.long),
        packing.video_latent_num_frames(frames),
        h // 16,
        w // 16,
        packing.audio_latent_num_frames(frames),
        (1, 2, 2),
        (),
    )
    pos = layout.position_ids
    return torch.cat([pos, torch.zeros(rung - pos.shape[0], 3, dtype=pos.dtype)])


print("threads", torch.get_num_threads(), "F", F, torch.__version__)
for tokens, rung, hw in (
    (40, 79872, (768, 1344)),
    (41, 79872, (768, 1344)),
    (333, 79872, (768, 1344)),
    (40, 36864, (512, 896)),
):
    pos = layout_pos(tokens, rung, h=hw[0], w=hw[1])
    best = [9, 9]
    for i in range(5):
        t = time.time()
        rc, rs = reference(pos)
        best[0] = min(best[0], time.time() - t)
        t = time.time()
        fc, fs = fast(pos)
        best[1] = min(best[1], time.time() - t)
    same = torch.equal(rc.view(torch.int32), fc.view(torch.int32)) and torch.equal(
        rs.view(torch.int32), fs.view(torch.int32)
    )
    print(
        f"tokens {tokens} rung {rung} rows {tuple(rc.shape)} reference {best[0]:.4f} fast {best[1]:.4f} bit-equal {same}",
        "unique",
        [int(torch.unique(pos[:, a]).shape[0]) for a in range(3)],
    )
