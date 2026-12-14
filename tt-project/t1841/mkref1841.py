"""Task 1841: make ref1841.py from task 1517's wrapper (ref1517.py): the reference path of the authors' Flash code.

Changes, each an exact replacement that must match once: `--reference` (repeatable, the authors' cli order), workflow
ref2va, references loaded as the authors' cli.load_references does, the Flash transformer put in as `transformer_ref`,
the draw names (one `condition` per picture or video reference, then video, audio), and the references' sha256 in the
record of what the text state was made from.
"""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
text = src.read_text()


def swap(old, new):
    global text
    if text.count(old) != 1:
        raise SystemExit(f"expected one match, found {text.count(old)}: {old[:70]!r}")
    text = text.replace(old, new)


swap('ap.add_argument("--text-only", action="store_true",',
     'ap.add_argument("--reference", action="append", default=[],\n'
     '                help="task 1841: a reference file (picture, video or sound), repeatable, in the authors\' command-line "\n'
     '                     "order: the ref2va workflow (cli.py: `--reference`), prompt tags <Picture i> / <Audio i>")\n'
     'ap.add_argument("--text-only", action="store_true",')
swap('workflow = "fl2va" if a.image else "t2va"\n',
     'if a.reference and a.image:\n'
     '    raise SystemExit("--reference with --image: the authors\' cli refuses it (ref2va takes no start frame)")\n'
     'workflow = "ref2va" if a.reference else "fl2va" if a.image else "t2va"\n'
     'if workflow == "ref2va" and a.which != "flash":\n'
     '    raise SystemExit("--reference is wired for flash only")\n')
swap('text_made_from = dict(\n',
     'REFERENCE_KINDS = {}\n'
     'if a.reference:\n'
     '    # as the authors\' cli.load_references: the kind by suffix, the diffusers reference classes, command-line order\n'
     '    from diffusers.modular_pipelines.minimax_h3 import (MiniMaxH3AudioReference, MiniMaxH3ImageReference,\n'
     '                                                        MiniMaxH3VideoReference)\n'
     '    from hyperflow_h3_flash import cli as flash_cli\n'
     '\n'
     '    paths = [Path(p) for p in a.reference]\n'
     '    problem = flash_cli.reference_problem(paths)\n'
     '    if problem:\n'
     '        raise SystemExit(f"references refused by the authors\' own check: {problem}")\n'
     '    loaders = {"image": MiniMaxH3ImageReference, "video": MiniMaxH3VideoReference, "audio": MiniMaxH3AudioReference}\n'
     '    REFERENCE_KINDS = {str(p): flash_cli.reference_kind(p) for p in paths}\n'
     '    call_kwargs["references"] = [loaders[flash_cli.reference_kind(p)].from_file(str(p)) for p in paths]\n'
     '    for p in paths:\n'
     '        say(f"reference {p}: {REFERENCE_KINDS[str(p)]}, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}")\n'
     'text_made_from = dict(\n'
     '    **(dict(reference_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.reference],\n'
     '            reference_kinds=list(REFERENCE_KINDS.values())) if a.reference else {}),\n')
swap('    if a.last_image:\n        made = json.loads(', '    if a.last_image or a.reference:\n        made = json.loads(')
swap('    pipe.update_components(transformer=flash_transformer)\n',
     '    pipe.update_components(**{"transformer_ref" if workflow == "ref2va" else "transformer": flash_transformer})\n')
swap('transformer = pipe.transformer\n',
     'transformer = pipe.transformer_ref if workflow == "ref2va" else pipe.transformer\n')
swap('    order = (("condition", "condition2") if a.last_image else ("condition",)) if a.image else ()\n',
     '    order = (("condition", "condition2") if a.last_image else ("condition",)) if a.image else ()\n'
     '    if a.reference:  # ref2va (before_denoise.py): one draw per picture or video reference, sound is never noised\n'
     '        noised = sum(kind in ("image", "video") for kind in REFERENCE_KINDS.values())\n'
     '        order = tuple("condition" if i == 0 else f"condition{i + 1}" for i in range(noised))\n')
swap('prompt = Path(a.prompt_file).read_text()\n',
     'prompt = Path(a.prompt_file).read_text().strip()  # as the driver of our port reads it (drive1808.py)\n')
dst.write_text(text)
print(f"wrote {dst}: {len(text.splitlines())} lines")
