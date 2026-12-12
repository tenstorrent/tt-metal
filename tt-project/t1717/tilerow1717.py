"""t1717: ref2va packed length, bucket rung and adaLN tile-row map for a 10 s 1344x768 request with
first + last frame pictures and one audio reference of L seconds. CPU only, no device.

Layout recipe: test_packing_minimax_h3.py (`_text_tags`, `_ref2va_layout`). Row routing: `_denoise`
(`build_slot_routing` + `adaln_indices` + `tilerow_remap` on the rung-padded table).
"""

import math
import statistics
import sys
import time

import numpy as np
import torch

from models.tt_dit.models.transformers.minimax_h3.adaln_tilerow import DEFAULT_MAX_MIXED_TILES, tilerow_remap
from models.tt_dit.pipelines.minimax_h3 import packing as p
from models.tt_dit.pipelines.minimax_h3 import packing_ref2va as rp
from models.tt_dit.pipelines.minimax_h3 import references as R

try:
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import (
        MINIMAX_H3_REF2VA_BUCKET_LADDER as LADDER_QUAD,
    )
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import (
        MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 as LADDER_4X8,
    )
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import select_bucket

    SOURCE = "pipeline_minimax_h3 (imported)"
except Exception as err:  # CPU import of the pipeline module failed: copy the ladders and the rule
    SOURCE = f"COPIED from pipeline_minimax_h3.py lines 420-468 (import failed: {type(err).__name__}: {err})"
    LADDER_QUAD = (32768, 61440, 86016, 118784, 176128, 245760, 326656)
    LADDER_4X8 = (
        24064, 28416, 33536, 39680, 46848, 55296, 65280, 76800, 90368, 106496, 125440, 147712, 173824,
        204544, 212992, 240640, 283136, 326656,
    )  # fmt: skip

    def select_bucket(seq_len, ladder):
        for rung in ladder:
            if seq_len <= rung:
                return rung
        raise ValueError(f"packed sequence length {seq_len} exceeds the top bucket {ladder[-1]}")


TEXT_LEN = 997
VISION_BLOCK = slice(20, 70)
SP_FACTOR = 8  # 4x8 mesh: SP axis is the 8 side
SP_QUAD = 32
NUM_FRAMES = 243  # get_num_frames(10 s) = align(240) -> 17n + 5
TARGET_H, TARGET_W = 768, 1344
LATENT_H, LATENT_W = TARGET_H // 16, TARGET_W // 16  # 48, 84
AUDIO_SR = 32000  # recipe's audio_sampling_rate
REPEATS = 3


def text_tags():
    tags = torch.ones(TEXT_LEN, dtype=torch.long)
    tags[VISION_BLOCK] = p.MINIMAX_H3_VIDEO_TAG
    return tags


def build_layout(audio_seconds):
    """first + last frame pictures (+ one audio reference of `audio_seconds`), a 243-frame 1344x768 target."""
    picture = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
    refs = [
        rp.MiniMaxH3Reference(image=picture, anchor="first"),
        rp.MiniMaxH3Reference(image=picture, anchor="last"),
    ]
    if audio_seconds is not None:
        refs.append(rp.MiniMaxH3Reference(audio=torch.zeros(2, int(round(audio_seconds * AUDIO_SR)))))
    prepared, num_frames = R.prepare_references(
        refs, NUM_FRAMES, AUDIO_SR, target_height=TARGET_H, target_width=TARGET_W
    )
    for reference in prepared:
        if reference.kind == "image":
            reference.latent_width, reference.latent_height = (side // 16 for side in reference.image.size)
        else:  # encode_references: ceil(samples / hop)
            reference.num_audio_latents = math.ceil(reference.waveform.shape[-1] / R.MINIMAX_H3_AUDIO_HOP)
    frames, audio = p.video_latent_num_frames(num_frames), p.audio_latent_num_frames(num_frames)
    layout = rp.build_ref2va_packed_sequence(text_tags(), prepared, frames, LATENT_H, LATENT_W, audio, (1, 2, 2))
    return layout, num_frames, frames, audio


def row_adaln_of(layout):
    row_slot, slot_roles = p.build_slot_routing(layout, roles=p.MINIMAX_H3_ADALN_ROLES)
    return p.adaln_indices(layout.token_tags, row_slot), slot_roles


def worst_mixed(padded, sp, tile=32):
    tiles = padded.reshape(-1).to(torch.int64).reshape(sp, -1, tile)
    mixed = (tiles != tiles[..., :1]).any(dim=-1)
    return int(mixed.sum(dim=-1).max())


def tile_rows_at(row_adaln, num_rows, rung, sp):
    """(ok, worst mixed tiles on a device, remap seconds) for the table padded to `rung`, as `_denoise` does."""
    padded = torch.cat([row_adaln, torch.zeros(rung - row_adaln.shape[0], dtype=row_adaln.dtype)])
    worst = worst_mixed(padded, sp)
    t = time.perf_counter()
    try:
        tilerow_remap(padded, num_rows=num_rows, sp_factor=sp, max_mixed_tiles=DEFAULT_MAX_MIXED_TILES)
        ok = True
    except ValueError:
        ok = False
    assert ok == (worst <= DEFAULT_MAX_MIXED_TILES), (ok, worst)
    return ok, worst, time.perf_counter() - t


def evaluate(audio_seconds):
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        layout, num_frames, frames, audio = build_layout(audio_seconds)
        times.append(time.perf_counter() - t)
    seq = layout.sequence_length
    row_adaln, slot_roles = row_adaln_of(layout)
    num_rows = len(slot_roles) * p.MINIMAX_H3_MODALITY_NUM
    out = {
        "L": audio_seconds,
        "seq": seq,
        "cond_video": layout.num_condition_video_rows,
        "cond_audio": layout.num_condition_audio_rows,
        "rung_4x8": select_bucket(seq, LADDER_4X8),
        "rung_quad": select_bucket(seq, LADDER_QUAD),
        "dyn_pad": p.padded_sequence_length(seq, SP_FACTOR),
        "build_s": statistics.median(times),
        "frames": (num_frames, frames, audio),
    }
    out["ok_4x8"], out["worst_4x8"], out["remap_s"] = tile_rows_at(row_adaln, num_rows, out["rung_4x8"], SP_FACTOR)
    out["ok_dyn"], out["worst_dyn"], _ = tile_rows_at(row_adaln, num_rows, out["dyn_pad"], SP_FACTOR)
    out["ok_quad"], out["worst_quad"], _ = tile_rows_at(row_adaln, num_rows, out["rung_quad"], SP_QUAD)
    return out


def main():
    lines = []

    def emit(text=""):
        print(text)
        lines.append(text)

    emit(f"ladders: {SOURCE}")
    emit(
        f"request: 1344x768, {NUM_FRAMES} frames (10 s), text {TEXT_LEN} rows, latent {LATENT_H}x{LATENT_W}, "
        f"first+last picture anchors; sp_factor {SP_FACTOR} (4x8) / {SP_QUAD} (quad); "
        f"max_mixed_tiles {DEFAULT_MAX_MIXED_TILES}"
    )
    header = (
        f"{'audio ref':>9} {'seq len':>8} {'cond vid':>8} {'cond aud':>8} | {'rung 4x8':>8} {'rung quad':>9} | "
        f"{'mixed@4x8':>9} {'tile_rows':>9} | {'dyn pad':>7} {'mixed':>5} {'tile_rows':>9} | "
        f"{'mixed@quad':>10} {'tile_rows':>9} | {'build s':>7}"
    )
    emit(header)
    emit("-" * len(header))
    cases = [4.46, 5.0, 6.5, 7.29, 8.0, None]
    results = []
    for case in cases:
        r = evaluate(case)
        results.append(r)
        label = "none" if r["L"] is None else f"{r['L']:g} s"
        emit(
            f"{label:>9} {r['seq']:>8} {r['cond_video']:>8} {r['cond_audio']:>8} | {r['rung_4x8']:>8} {r['rung_quad']:>9} | "
            f"{r['worst_4x8']:>9} {str(r['ok_4x8']):>9} | {r['dyn_pad']:>7} {r['worst_dyn']:>5} {str(r['ok_dyn']):>9} | "
            f"{r['worst_quad']:>10} {str(r['ok_quad']):>9} | {r['build_s']:>7.3f}"
        )
    num_frames, frames, audio = results[0]["frames"]
    emit(f"frames {num_frames}, latent frames {frames}, target audio latents {audio} (assumed 10 s = 243 frames)")
    remap_ms = ", ".join("%.0f ms" % (r["remap_s"] * 1000) for r in results)
    emit(f"tilerow_remap host time at the 4x8 rung, per row above: {remap_ms}")

    emit()
    emit("rung on the 4x8 ladder, audio reference 1.0 to 10.0 s in 0.5 s steps")
    emit(f"{'L':>5} {'seq len':>8} {'rung 4x8':>8} {'tile_rows@rung':>14} {'tile_rows@dyn':>13}")
    grid = [1.0 + 0.5 * i for i in range(19)]
    previous = None
    changes = []
    flips = []
    prev_flags = None
    for audio_seconds in grid:
        layout, *_ = build_layout(audio_seconds)
        seq = layout.sequence_length
        rung = select_bucket(seq, LADDER_4X8)
        row_adaln, slot_roles = row_adaln_of(layout)
        num_rows = len(slot_roles) * p.MINIMAX_H3_MODALITY_NUM
        ok_rung, *_ = tile_rows_at(row_adaln, num_rows, rung, SP_FACTOR)
        ok_dyn, *_ = tile_rows_at(row_adaln, num_rows, p.padded_sequence_length(seq, SP_FACTOR), SP_FACTOR)
        emit(f"{audio_seconds:>5g} {seq:>8} {rung:>8} {str(ok_rung):>14} {str(ok_dyn):>13}")
        if previous is not None and rung != previous[1]:
            changes.append(f"{previous[0]:g} -> {audio_seconds:g} s: {previous[1]} -> {rung}")
        if prev_flags is not None and (ok_rung, ok_dyn) != prev_flags[1]:
            flips.append(
                f"{prev_flags[0]:g} -> {audio_seconds:g} s: (rung, dyn) {prev_flags[1]} -> {(ok_rung, ok_dyn)}"
            )
        previous = (audio_seconds, rung)
        prev_flags = (audio_seconds, (ok_rung, ok_dyn))
    emit(f"4x8 rung changes: {changes if changes else 'none'}")
    emit(f"tile_rows flips on the grid: {flips if flips else 'none'}")

    with open("tt-project/t1717/tilerow1717.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
