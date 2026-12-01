"""Task 1100: add the plain-upscale block to two-pass/index.html and refresh its TABLE.txt copy.

  python -I index1100.py /home/smarton/fasth3/private/fine-noise/two-pass

Inserts one block (four plain clips, eight full-size pairs) before task 1094's first pair block, adds the four clips
to the single-clips list and the new files to the Files list, and writes the <pre> again from TABLE.txt. Also writes
alley-three/index.html's <pre> again from its README.txt. Each page is written to a temp file and renamed over.
Running it twice changes nothing more.
"""
import html
import os
import re
import sys

D = sys.argv[1]
ROWS = [  # clip id, scene heading, numbers line
    ("v1tm025-2p-bic-fl-c4-s42", "Hedgehog, seed 42: plain bicubic upscale",
     "shimmer 0.010 / 0.003 (whole frame / shelf plants); learned upscaler 0.011 / 0.008; 8 dense forwards 0.023 / 0.023; "
     "dddd 0.028 / 0.025. Detail 12.83 against 7.87 (learned) and 7.52 (8 dense)."),
    ("v1tm025-2p-tri-fl-c4-s42", "Hedgehog, seed 42: plain trilinear upscale",
     "shimmer 0.012 / 0.004; learned upscaler 0.011 / 0.008; 8 dense forwards 0.023 / 0.023; dddd 0.028 / 0.025. "
     "Detail 13.08 against 7.87 and 7.52."),
    ("v1tm025-2p-bic-fl-ca-s6", "Alley, seed 6: plain bicubic upscale",
     "shimmer 0.168 / 0.194 (whole frame / right wall); learned upscaler 0.126 / 0.156; 8 dense forwards 0.153 / 0.175; "
     "dddd 0.168 / 0.195."),
    ("v1tm025-2p-tri-fl-ca-s6", "Alley, seed 6: plain trilinear upscale",
     "shimmer 0.176 / 0.185; learned upscaler 0.126 / 0.156; 8 dense forwards 0.153 / 0.175; dddd 0.168 / 0.195."),
]
MARK = "<!-- task 1100 -->"


def video(src):
    return f"<video controls loop muted preload=metadata src='{src}'></video>"


def block():
    out = [MARK + "<h2>Task 1100: the same two-pass with a plain interpolation in place of the learned upscaler</h2>",
           "<p>By the rule written before the clips existed (AMENDMENT-plain-upscale.txt): bicubic 'the learned upscaler is "
           "needed', trilinear 'the learned upscaler is needed'. The hedgehog keeps its shimmer gain with both, the alley "
           "loses it with both. Each pair: the named clip on the left, the plain-upscale clip on the right, both labelled, "
           "2688x768. Same first-pass latent, noise, prompt and second pass as the learned clip; only the upscale differs. "
           "One clip a scene, one seed each (blx04 job 917). The looks in TABLE.txt are by AI on stills; the look at these "
           "playing pairs is open.</p>"]
    for cid, head, nums in ROWS:
        out.append(f"<h3>{head}</h3><p>{nums}</p>")
        for tag, what in (("learned", "against the two-pass clip with the learned upscaler (task 1094)"),
                          ("anchor", "against 8 dense forwards in one pass (task 1066)")):
            p = f"pairs/{cid}.vs-{tag}.full.mp4"
            assert os.path.exists(os.path.join(D, p)), p
            out.append(f"<p>{what}: <a href='{p}'>full size</a></p>{video(p)}")
    out.append("<h2>Task 1094's pairs</h2>")
    return "\n".join(out) + "\n"


def rename_over(path, text):
    tmp = path + ".tmp1100"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def main():
    p = os.path.join(D, "index.html")
    s = open(p).read()
    if MARK not in s:
        first = "<h3>Alley, seed 6: two-pass with 896x512 first pass</h3>"
        assert s.count(first) == 1
        s = s.replace(first, block() + first)
        clips = "".join(f"<a href='clips/{c}.mp4'>{c}.mp4</a>: two-pass, plain {'bicubic' if '-bic-' in c else 'trilinear'}"
                        f" upscale (task 1100)<br>" for c, _, _ in ROWS)
        for c, _, _ in ROWS:
            assert os.path.exists(os.path.join(D, "clips", c + ".mp4")), c
        end = "<br></p><h3>Files</h3>"
        assert s.count(end) == 1
        s = s.replace(end, "<br>" + clips + "</p><h3>Files</h3>")
        last = "<a href='ENHANCER.txt'>ENHANCER.txt</a></p>"
        assert s.count(last) == 1
        s = s.replace(last, "<a href='ENHANCER.txt'>ENHANCER.txt</a>, <a href='AMENDMENT-plain-upscale.txt'>"
                      "AMENDMENT-plain-upscale.txt</a>, <a href='UPSCALER-SIZE.txt'>UPSCALER-SIZE.txt</a>, "
                      "<a href='alley-three/index.html'>alley-three/</a> (three alley clips, the recipe's differences and "
                      "the stream-clip time estimates)</p>")
    table = html.escape(open(os.path.join(D, "TABLE.txt")).read())
    s, n = re.subn(r"(<h3>TABLE\.txt</h3><pre>).*(</pre>)", lambda m: m.group(1) + table + m.group(2), s, flags=re.S)
    assert n == 1
    rename_over(p, s)
    p3 = os.path.join(D, "alley-three", "index.html")
    s3 = open(p3).read()
    readme = html.escape(open(os.path.join(D, "alley-three", "README.txt")).read())
    s3, n = re.subn(r"(<pre>).*(</pre>)", lambda m: m.group(1) + readme + m.group(2), s3, flags=re.S)
    assert n == 1
    rename_over(p3, s3)
    print("ok", len(s), len(s3))


if __name__ == "__main__":
    main()
