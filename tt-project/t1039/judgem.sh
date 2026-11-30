#!/bin/bash
# t1039: after the AI's check of the Mystic logo boxes (logo/boxes.json), the logo and rule steps again. CPU only.
C=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
J=$(dirname "$(readlink -f "$0")")/judge1039.py
for fw in 8 6; do
  $C $PY "$J" logo mystic $fw && $C $PY "$J" rule mystic $fw
done
