#!/bin/bash
# Task 1409: the mechanical end, run model-free once the scoring of H4x's 3 orbit clips has ended (on_pass_cmd).
#   motion1409.sh puts the three dynamic_degree values in rows/look.json and re-runs the judge;
#   finish1409.py posts the note `ROWS mystic-h4x motion`, files the receipt of o497 and writes the hand-off.
# Safe to run twice. Exit 3: a VB line is missing (the wake reads the scoring logs).
set -eu
cd /home/smarton/fasth3/tt-metal/tt-project
bash t1409/motion1409.sh
exec /home/smarton/fasth3/tt-metal/python_env/bin/python -I t1409/finish1409.py
