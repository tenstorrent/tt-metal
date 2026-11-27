# t769: score clips one after another in ONE process. Why: the scoring cap on blx04 (user msg 1108): a task starts
# its clips one after another, never several at once (harness/bin/fasth3-vbcap pauses the excess; a paused process
# is not hung). Same VBench call as t444/vb444.py, one new VBench object per clip.
# Usage: vb769.py <list file> <log dir> [rows file]
#   list file: "<mp4> <tag>" per line, re-read after each clip, so lines may be added, removed or reordered while
#   this runs. A tag with a "VB " line in <log dir>/<tag>.log is skipped. Ends when no line is left to score.
#   rows file: one line appended per clip (the wake probe counts them).
import json, os, sys, tempfile, time, traceback, typing

import torch

torch.set_num_threads(int(os.environ.get("T769_VB_THREADS", "2")))
torch.serialization.add_safe_globals([typing.OrderedDict])
from vbench import VBench

# No dynamic_degree: a 0/1 per clip that decides nothing by #707's rule (cmp769.py's motion figure answers it) and
# about half of a clip's scoring time on blx04's 4 shared places.
DIMS = ["subject_consistency", "background_consistency", "motion_smoothness", "imaging_quality"]


def done(log):
    return os.path.exists(log) and any(l.startswith("VB ") for l in open(log, errors="replace"))


def todo(list_file, log_dir, failed):
    for line in open(list_file):
        parts = line.split()
        if len(parts) == 2 and parts[1] not in failed and not done(os.path.join(log_dir, parts[1] + ".log")):
            return parts
    return None


def score(path, tag):
    with tempfile.TemporaryDirectory() as tmp:
        VBench(device="cpu", full_info_dir="", output_path=tmp).evaluate(
            videos_path=path, name="eval", dimension_list=DIMS, prompt_list=[], mode="custom_input"
        )
        raw = json.load(open(os.path.join(tmp, "eval_eval_results.json")))
    return "VB " + json.dumps({"tag": tag, **{k: v[0] for k, v in raw.items()}})


def main(list_file, log_dir, rows=None):
    failed, n = set(), 0
    while (item := todo(list_file, log_dir, failed)) is not None:
        path, tag = item
        t0, log = time.time(), os.path.join(log_dir, tag + ".log")
        try:
            line = score(path, tag)
        except Exception:
            failed.add(tag)
            line = "FAILED " + traceback.format_exc().strip().splitlines()[-1][:300]
            traceback.print_exc()
        with open(log, "a") as f:
            f.write(line + "\n")
        n += 1
        msg = f"{time.strftime('%m-%d %H:%M %Z')} scored {tag} in {time.time() - t0:.0f} s: {line[:7].strip()}"
        print(msg, flush=True)
        if rows:
            with open(rows, "a") as f:
                f.write(msg + "\n")
                f.flush()
                os.fsync(f.fileno())
    print(f"vb769: {n} clips scored, {len(failed)} failed: {sorted(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
