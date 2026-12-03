"""t1190: builds tt-project/t1190/fwd1190.py from the untouched copy of tt-project/t1161/fwd1161.py (argv[1] -> argv[2])."""
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
new = Path(sys.argv[3]).read_text()

head = '#!/usr/bin/env python\n"""t1161:'
assert text.startswith(head)
text = text.replace(head, '#!/usr/bin/env python\n"""t1190: a copy of tt-project/t1161/fwd1161.py whose force_passes is replaced '
                    '(--left-temb, --left-keep, --left-check;\nsee force_passes). Everything else is task 1161\'s text, kept as it was.\n\nt1161:', 1)
old_import = "import argparse\nimport functools\n"
assert text.count(old_import) == 1
text = text.replace(old_import, "import argparse\nimport copy\nimport functools\n")
old_args = "a = ap.parse_args()\n"
assert text.count(old_args) == 1
text = text.replace(old_args, '''ap.add_argument("--left-temb", required=True,
                help="t1190: the device's time embedding (drive_t1161.py's embedder dump, key linear_2), given to "
                     "every block in place of this code's")
ap.add_argument("--left-keep", default=None, help="t1190: folder for the op outputs and AdaLN tables of both arms")
ap.add_argument("--left-check", default="0",
                help="t1190: blocks whose figure with this code's own time embedding is computed again (task 1161's "
                     "force.json holds it: a check that this copy measures the same thing)")
a = ap.parse_args()
''')
start = text.index("def force_passes(args, kwargs):\n")
end = text.index("def forward_or_force(*args, **kwargs):\n")
text = text[:start] + new.rstrip("\n") + "\n\n\n" + text[end:]
Path(sys.argv[2]).write_text(text)
