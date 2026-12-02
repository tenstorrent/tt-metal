"""Settings for the Python scripts here: .env next to this file (git-ignored), overridden by the environment."""

import os
import sys
from pathlib import Path

HALX_DIR = Path(__file__).resolve().parent


def load():
    f = HALX_DIR / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.split("#", 1)[0].strip())


def need(*names):
    """Return the values of the named settings; exit with a clear message if any is missing."""
    load()
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        sys.exit(
            f"{', '.join(missing)} not set: add to {HALX_DIR / '.env'} (see .env.example)"
        )
    return [os.environ[n] for n in names]


def get(name):
    load()
    return os.environ.get(name) or None
