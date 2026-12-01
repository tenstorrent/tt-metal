# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t1101: the sigma lists of the shortened two-pass arms, computed the way task 1094's SIGMAS.txt was.

The functions are task 1094's sigmas1094.py (ComfyUI's BasicScheduler, simple and linear_quadratic schedulers and the
workflow's video-to-audio sigma mapping, re-typed from ComfyUI commit 3b9177116cf5), unchanged and imported.
Usage: python sigmas1101.py <SIGMAS.txt> <sigmas.json>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t1094"))
import sigmas1094 as s  # noqa: E402

ARMS = (("P4", "first pass, 4 lcm forwards", "simple", 4, 1.0), ("P8", "first pass, 8 lcm forwards", "simple", 8, 1.0),
        ("S3", "second pass, 3 lcm forwards", "linear_quadratic", 3, 0.3),
        ("S2", "second pass, 2 lcm forwards", "linear_quadratic", 2, 0.3))


def main():
    table = s.flow_sigma_table(s.SHIFT_VIDEO)
    lines = ["ComfyUI commit %s (functions: tt-project/t1094/sigmas1094.py, unchanged)" % s.COMFY_SHA,
             "sigma table: 1000 entries, shift %g video, %g audio" % (s.SHIFT_VIDEO, s.SHIFT_AUDIO), ""]
    out = {}
    for name, what, scheduler, steps, denoise in ARMS:
        video, full, total = s.basic_scheduler(table, scheduler, steps, denoise)
        audio = s.audio_sigmas(video)
        out[name] = {"scheduler": scheduler, "steps": steps, "denoise": denoise, "total_steps": total,
                     "video": [float(x) for x in video], "audio": [float(x) for x in audio]}
        lines.append("%s  %s: BasicScheduler(%s, steps %d, denoise %g), total_steps %d" % (name, what, scheduler, steps, denoise, total))
        if denoise < 1:
            lines.append("  full %d-step list: %s" % (total, s.fmt(full)))
        lines.append("  video sigmas (%d): %s" % (len(video), s.fmt(video)))
        lines.append("  audio sigmas (%d): %s" % (len(audio), s.fmt(audio)))
        if denoise < 1:
            v0, a0 = float(video[0]), float(audio[0])
            lines.append("  start latent: video x = %.6f * noise + %.6f * upscaled_latent" % (v0, 1.0 - v0))
            lines.append("                audio (own scale) x = %.6f * noise + %.6f * pass1_audio" % (a0, 1.0 - a0))
        lines.append("")
    Path(sys.argv[1]).write_text("\n".join(lines))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
