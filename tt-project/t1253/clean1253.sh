#!/bin/bash
# task 1253: removes the lossless frames of a warm-up render once its timed clip is kept (warm-ups are never measured),
# so stages 2 and 3 together stay under the 5 G data rule. Ends when chains c and d have both ended.
for i in $(seq 1 540); do  # three hours at most
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-1344x768-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-1344x768-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-1344x768-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-4-1344x768-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-1344x768-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-1344x768-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-1344x768-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-8-1344x768-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-1344x768-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-1344x768-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-1344x768-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-15-1344x768-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x1344-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x1344-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x1344-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x1344-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x1344-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x1344-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x1344-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x1344-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x768-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x768-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x768-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-5-768x768-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x768-f6-eu-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x768-f6-eu-s44-w.yuv
  [ -e /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x768-f8-2p-s44.json ] && rm -f /home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-6-768x768-f8-2p-s44-w.yuv
  [ -e /home/smarton/fasth3/tt-metal/tt-project/t1253/c.done ] && [ -e /home/smarton/fasth3/tt-metal/tt-project/t1253/d.done ] && break
  sleep 20
done
exit 0
