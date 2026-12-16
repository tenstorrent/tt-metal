# Task 1944 (read-only): what was written in the folder in the last 24 h (times in UTC as the box keeps them).
F=/mnt/raid/smarton/fasth3-t1841
echo "now $(date -u '+%F %H:%M') UTC"
find "$F" -xdev \( -mmin -1440 -o -cmin -1440 \) -printf 'm=%TF %TH:%TM c=%CF %CH:%CM %y %s %P\n' 2>/dev/null | sort | cut -c1-200
