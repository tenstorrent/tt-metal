"""Where requests land on the tree's ladder and on serving's 2048-row ladder, with 79872 off and on the floor list."""
import os, sys
from types import SimpleNamespace
from models.tt_dit.pipelines.minimax_h3 import packing, policy
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from models.tt_dit.tests.models.minimax_h3.test_flash_minimax_h3 import _built_base_pipeline

pf.is_blackhole = lambda: True
os.environ.pop(pf.TABLE_FLOOR_FLAG, None)
FL = ("first", "last")


def pipe(dense):
    p = _built_base_pipeline()
    p.__class__ = pf.MiniMaxH3FlashPipeline
    p.vae_config = SimpleNamespace(spatial_compression_ratio=16)
    p.bucket_ladder = p._ladder_with_floor_rungs(p.bucket_ladder)
    if dense:  # serving's h3_dense_ladder: a rung every 2048 rows up to min(131072, top)
        lad = p.bucket_ladder
        top = min(131072, lad[-1])
        p.bucket_ladder = tuple(sorted(set(lad) | set(range(2048 * -(-lad[0] // 2048), top + 1, 2048))))
    return p


def cell(aspect, seconds, anchors, prompt):
    h, w = packing.resolve_canvas_size(*aspect)
    rows = (h // packing.MINIMAX_H3_CANVAS_MULTIPLE) * (w // packing.MINIMAX_H3_CANVAS_MULTIPLE)
    frames = policy.get_num_frames(seconds)
    audio, video = packing.audio_latent_num_frames(frames), packing.video_latent_num_frames(frames) * rows
    return packing.packed_sequence_length(prompt, audio, video, len(anchors) * rows), (h // 16, w // 16)


for label, rungs in (("base", (77824, 113664)), ("head", (77824, 79872, 113664))):
    pf.FLASH_TABLE_FLOOR_RUNGS = {("t2va", 4, 8): rungs}
    for dense in (False, True):
        p = pipe(dense)
        out = []
        for name, aspect, anchors, prompt in (
            ("fl 16:9 short", (16, 9), FL, 2288),
            ("fl 16:9 served-len", (16, 9), FL, 2288 + 235),
            ("fl 21:9 served-len", (21, 9), FL, 2288 + 235),
            ("fl 9:16 short", (9, 16), FL, 2288),
            ("fl 9:16 served-len", (9, 16), FL, 2288 + 235),
            ("first 16:9 short", (16, 9), ("first",), 1200),
            ("first 16:9 long", (16, 9), ("first",), 1200 + 2400),
            ("text 16:9 short", (16, 9), (), 100),
            ("text 16:9 long", (16, 9), (), 4500),
        ):
            tokens, canvas = cell(aspect, 10, anchors, prompt)
            out.append(f"{name}: {tokens}->{p._select_bucket(tokens, anchors, canvas=canvas)}")
        print(label, "dense" if dense else "tree ", "floor rows", sorted(p._table_floor_rows()), "| " + "; ".join(out))
