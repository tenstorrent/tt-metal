"""tau2 CLI entry for tau2_run.py (run with the tau2 venv's python). The judge routing lives in
tau2_site/sitecustomize.py so that tau2's spawned worker processes get it too: tau2's retail tasks score
DB x NL_ASSERTION, and its NL-assertion judge (default gpt-5.4-mini), semantic-communication scorer (gpt-5.5) and
environment interface agent (gpt-4.1) need an external API key this host does not have; they are replaced by the
served model (TAU2_JUDGE_MODEL / TAU2_JUDGE_BASE) at temperature 0 with thinking off."""
import sys

import tau2.config as C  # noqa: F401  (patched by sitecustomize when TAU2_JUDGE_MODEL is set)
from tau2.cli import main

if __name__ == "__main__":
    sys.exit(main())
