"""t1572: what the server's export does to Cb at frame 8 of one clip, per arm (off, old trim, new trim).

The 2x crop of the 8 s 768x768 seed 44 clip shows letter outlines in the Cb view of new + export that old + export
lacks. This reads whether export alone draws them too: the export's own change of Cb (arm + export minus arm), split
by the luma band of the pixel, and one picture of the three Cb views side by side. CPU only; the first frames only
(the hold is causal: frame 8 depends on frames 0-8)."""
import sys

import numpy as np
from PIL import Image

import recompute1572 as r

HEAD = 24


def main(name, width, height, picture_path, off_path, out_dir, window):
    width, height = int(width), int(height)
    x, y, w, h = (int(v) // 2 for v in window.split(","))
    rows = height * 3 // 2
    off = np.memmap(off_path, np.uint8, "r").reshape(-1, rows, width)[:HEAD]
    image = Image.open(picture_path).convert("RGB")
    picture = np.asarray(image)
    old, new, server = r.tree_trim(r.OLD), r.tree_trim(r.NEW), r.server_export()
    base = new._picture_magnitude(picture)
    arms = {"off": np.array(off)}
    for label, module in (("old", old), ("new", new)):
        frames = np.array(off)
        module.ChromaRampTrim(height, None, lambda line: None, picture)(frames)
        arms[label] = frames
    luma = off[8, :height].reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
    groups = {
        "dark <90": luma < 90,
        "field 90-135": (luma >= 90) & (luma < 135),
        "edge 135-190": (luma >= 135) & (luma < 190),
        "bright >=190": luma >= 190,
    }
    views = []
    for label, frames in arms.items():
        out = frames.copy()
        hold = server.ToneHold(image, server.TONE_HOLD_FRAMES, match=True)
        for i in range(r.TRACE):
            hold(out[i : i + 1])
        hold(out[r.TRACE :])
        out = server.pin_first_frame(out, image)
        cb = lambda f: f[8, height : height + height // 4].reshape(height // 2, width // 2).astype(np.int16)
        change = cb(out) - cb(frames)
        print(
            f"{label}+exp colour at frame 8: {new._magnitude(out[8], height) / base:.4f}; export's change of Cb, mean by luma group"
        )
        for group, mask in groups.items():
            whole, win = change[mask], change[y : y + h, x : x + w][mask[y : y + h, x : x + w]]
            print(
                f"   {group:13s} frame {whole.mean():+.3f} ({whole.size} px)   window {win.mean() if win.size else float('nan'):+.3f} ({win.size} px)"
            )
        counts = {int(v): int((change == v).sum()) for v in np.unique(change)}
        print(f"   counts by code value: {counts}")
        view = cb(out)[y : y + h, x : x + w].astype(np.float32)
        views.append(
            np.clip(128 + 8 * (view - view.mean()), 0, 255).astype(np.uint8).repeat(4, axis=0).repeat(4, axis=1)
        )
        views.append(
            np.clip(128 + 100 * change[y : y + h, x : x + w], 0, 255)
            .astype(np.uint8)
            .repeat(4, axis=0)
            .repeat(4, axis=1)
        )
    path = f"{out_dir}/outline-{name}-f8.png"
    Image.fromarray(np.concatenate(views, axis=1)).save(path)
    print(
        "wrote", path, "(per arm off, old, new: the Cb view after export, then export's change of Cb x100 about grey)"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
