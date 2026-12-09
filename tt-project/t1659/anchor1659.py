"""anchor1659.py: the two things of ref1659.py that are ours, apart from the authors' code, so that check1659.py can
test them without loading the model: our tree's anchored position ids on the authors' packed ref2va sequence
(packing_ref2va.build_ref2va_packed_sequence at bb3645e89ac9) and the device arm's start noise by its seeds
(tt-project/t1524/drive_t1524.py same_noise). `bd` is diffusers.modular_pipelines.minimax_h3.before_denoise."""
import hashlib

import numpy as np
import torch

ORDER = ("condition-first", "condition-last", "video", "audio")
CONDITION_SEED_OFFSET = {"condition-first": 1000003, "condition-last": 2000003}


def sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().float().numpy().tobytes()).hexdigest()


def temporal_span(bd, num_latent_frames):
    """packing._temporal_position_span of our tree: the numpy sum of the per-latent spans."""
    spans = np.ones(num_latent_frames) * bd._ROPE_FRAME_RESCALE
    for i, frames in enumerate(bd._ROPE_FRAMES_PER_LATENT):
        spans[i :: len(bd._ROPE_FRAMES_PER_LATENT)] *= frames
    return float(spans.sum())


def anchor_position_ids(bd, position_ids, *, num_text, picture_rows, reference_audio_rows, num_latent_frames,
                        latent_height, latent_width, num_audio_latents, patch_size, audio_channels):
    """Rewrites, in place, the position ids the authors' build made for two plain picture references: each picture's
    rows take the target's own grid at the time of the clip's first or last latent frame, and the sound and video
    rows start where the text ends (the pictures take no slot on the shared time axis). Returns what it did."""
    theirs = position_ids.clone()
    _, patch_h, patch_w = patch_size
    grid, width_grid = bd._frame_position_grid(latent_height, latent_width, patch_h, patch_w)
    per = grid.shape[0]
    if picture_rows != 2 * per or reference_audio_rows != 0:
        raise SystemExit(f"not two pictures of the target's size: {picture_rows} picture rows ({per} a frame), "
                         f"{reference_audio_rows} reference sound rows")
    origin = float(num_text)
    audio_start = num_text + picture_rows
    video_start = audio_start + num_audio_latents * audio_channels
    if video_start + num_latent_frames * per != position_ids.shape[0]:
        raise SystemExit(f"row count {position_ids.shape[0]} is not text + pictures + sound + video")
    last_time = origin + temporal_span(bd, num_latent_frames) - bd._ROPE_FRAME_RESCALE
    bd._fill_audio_positions(position_ids, slice(audio_start, video_start), num_audio_latents, origin, width_grid,
                             audio_channels)
    frame_time = bd._temporal_position_grid(num_latent_frames, origin)
    position_ids[video_start:, 0] = frame_time.repeat_interleave(per)
    position_ids[video_start:, 1:] = grid.repeat(num_latent_frames, 1)
    for index, time_ in enumerate((origin, last_time)):
        rows = slice(num_text + index * per, num_text + (index + 1) * per)
        position_ids[rows, 0] = time_
        position_ids[rows, 1:] = grid
    # The first picture sits on the rows of the clip's first latent frame. The last one has the same grid at the time
    # of the clip's last pixel frame (origin + span - 5/3), which is inside the last latent frame, after its start.
    last = position_ids[position_ids.shape[0] - per:]
    same = (torch.equal(position_ids[num_text:num_text + per], position_ids[video_start:video_start + per])
            and torch.equal(position_ids[num_text + per:num_text + 2 * per, 1:], last[:, 1:])
            and float(last[0, 0]) < last_time < float(last[0, 0]) + 4 * bd._ROPE_FRAME_RESCALE + 1e-9)
    if not same:
        raise SystemExit("the pictures' rows are not at the positions of the clip's first and last frame")
    return dict(rows=int(position_ids.shape[0]), text=num_text, pictures=picture_rows, audio_start=audio_start,
                video_start=video_start, origin=origin, last_time=last_time,
                changed_rows=int((theirs != position_ids).any(dim=1).sum()), pictures_on_end_frames=True,
                sha256=hashlib.sha256(position_ids.double().numpy().tobytes()).hexdigest()[:16])


def check_against_tree(path, position_ids, video_indices, audio_indices, token_tags=None):
    """Equality by tensor with what our tree built for the same request (tree1659.py wrote the file)."""
    want = torch.load(path, weights_only=True)
    ours = want["position_ids"].double()
    if ours.shape != position_ids.shape or not torch.equal(ours, position_ids.double()):
        worst = float((ours - position_ids.double()).abs().max()) if ours.shape == position_ids.shape else None
        raise SystemExit(f"position ids differ from our tree's: shapes {tuple(ours.shape)} and "
                         f"{tuple(position_ids.shape)}, largest difference {worst}")
    pairs = [("video_indices", want["video_indices"], video_indices), ("audio_indices", want["audio_indices"], audio_indices)]
    if token_tags is not None and "token_tags" in want:
        pairs.append(("token_tags", want["token_tags"], token_tags))
    for name, x, y in pairs:
        if not torch.equal(x.long(), y.long()):
            raise SystemExit(f"{name} differ from our tree's")
    return True


class OurNoise:
    """The device arm's draws: video then sound from one generator of the seed with no picture draw ahead, each
    picture's noise from a generator of its own."""

    def __init__(self, seed):
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)

    def draw(self, name, shape):
        if name in CONDITION_SEED_OFFSET:
            generator = torch.Generator().manual_seed(self.seed + CONDITION_SEED_OFFSET[name])
        elif name in ("video", "audio"):
            generator = self.generator
        else:
            raise SystemExit(f"a noise draw named {name}: not the request this script knows")
        return torch.randn(tuple(shape), generator=generator, dtype=torch.float32)


def noise_rows_sha(bd, draws, patch_size):
    """sha256[:16] of the patchified rows, as tt-project/t1524/drive_t1524.py records them in arm.json."""
    video = bd.patchify_video_latents(draws[2], patch_size)
    condition = torch.cat([bd.patchify_video_latents(d, patch_size) for d in draws[:2]], dim=0)
    return dict(video_sha=sha(video)[:16], audio_sha=sha(draws[3])[:16], condition_sha=sha(condition)[:16],
                video_rows=list(video.shape), condition_rows=list(condition.shape))
