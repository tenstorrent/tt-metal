"""Which t2va requests pack to 77825..79872 rows (the rung 79872 on a 2048-row ladder), by kind, with the prompt range."""
from models.tt_dit.pipelines.minimax_h3 import packing, policy

MAXT = policy.MINIMAX_H3_MAX_TEXT_TOKENS
for aspect in ((16, 9), (21, 9), (9, 16), (1, 1), (4, 3), (3, 4)):
    try:
        h, w = packing.resolve_canvas_size(*aspect)
    except Exception as e:  # an aspect the tree does not offer
        print(aspect, "not offered:", str(e)[:60])
        continue
    rows = (h // packing.MINIMAX_H3_CANVAS_MULTIPLE) * (w // packing.MINIMAX_H3_CANVAS_MULTIPLE)
    for seconds in (4, 5, 6, 8, 9, 10, 12, 15):
        frames = policy.get_num_frames(seconds)
        audio, video = packing.audio_latent_num_frames(frames), packing.video_latent_num_frames(frames) * rows
        for anchors in ((), ("first",), ("first", "last")):
            base = packing.packed_sequence_length(0, audio, video, len(anchors) * rows)
            lo, hi = max(1, 77825 - base), min(MAXT, 79872 - base)
            if lo <= hi:
                print(f"{w}x{h} {seconds}s {'+'.join(anchors) or 'text'}: base {base}, prompt tokens {lo}..{hi}")
