"""t1099: what a job's log says about its prompt. Prints, a case of each case file, the prompt's length, sha256 (first
16 hex), start and sheet markers, its token count under the pipeline's tokenizer (add_special_tokens=False, as _build_presentation
does) and the 'presentation tokens' a log line must then show for 0, 1 and 2 keyframes at a vision-token count.
Usage (python -I, from another directory): tokcount.py <tokenizer dir> <case file> [<case file>...]
"""
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

MARKS = ("Reference sheet", "Top Row", "Middle Row", "Generated video", "<Picture", "lock")
tok = AutoTokenizer.from_pretrained(sys.argv[1])
label = len(tok("<Picture 1>: ", add_special_tokens=False)["input_ids"])
print(json.dumps({"label_tokens": label, "per_keyframe_non_pad": label + 2}))


def walk(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, path + (str(i),))
    elif isinstance(node, str) and len(node) > 80:
        yield path, node


for f in sys.argv[2:]:
    for path, text in walk(json.loads(Path(f).read_text())):
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        print(
            json.dumps(
                {
                    "file": f,
                    "key": "/".join(path),
                    "chars": len(text),
                    "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                    "tokens": n,
                    "non_pad_1kf": n + label + 2,
                    "non_pad_2kf": n + 2 * (label + 2),
                    "marks": [m for m in MARKS if m.lower() in text.lower()],
                    "first120": text[:120],
                }
            )
        )
