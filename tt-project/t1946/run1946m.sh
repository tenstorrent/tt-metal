#!/bin/bash
cd /mnt/raid/smarton/fasth3-t1735 || exit 2
P=venv/bin/python
nice -n 19 $P -I scripts/extra1946.py clips/e1946c work/extra-e1946c.jsonl
nice -n 19 $P -I scripts/measure1735.py clips set dl-ecapa dl-whisper work clips/e1946c work/measures-e1946c.jsonl > work/measures-e1946c.log 2>&1
echo done > work/measures-e1946c.done
