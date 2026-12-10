#!/bin/bash
# starttf1678.sh: the remote steps of chaintf1678.sh on yyz2-c31u02 (start | poll | stop), task 1678's own folder only
T=/mnt/raid/smarton/fasth3-t1678
[ "$(hostname -s)" = bh-glx-803-c31u02 ] || exit 9
cd $T || exit 8
case ${1:-poll} in
  start)
    rm -f tf.rc stop
    setsid nohup bash bin/jobtf1678.sh > /dev/null 2>&1 < /dev/null &
    echo started ;;
  poll)
    s36=""; [ -e tf36/DONE ] && s36=tf36-done
    echo "rc=$(cat tf.rc 2> /dev/null) state=$(cat state-tf 2> /dev/null) $s36 | $(tail -n 1 tf36/status.txt 2> /dev/null | cut -c1-110) | $(tail -n 1 tf24/status.txt 2> /dev/null | cut -c1-110)" ;;
  stop) touch stop; echo "stop file set" ;;
esac
