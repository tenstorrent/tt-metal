cd "$(dirname "$0")"
WL1_ABS=1427584 bash ../devjob.sh gap_plus32k 300 150 -- python gap_probe.py
WL1_ABS=1394816 bash ../devjob.sh gap_plus64k 300 150 -- python gap_probe.py
