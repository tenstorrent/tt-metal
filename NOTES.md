# t279 notes

- Code commit: 6fcbdc00b24 (test only) on top of t48 a5a774ea17f.
- Device job: blx01 broker job 046, submitted 2026-10-08 12:26 UTC, -t 600.
  Script /var/tmp/fasth3/t279/run279.sh on blx01: copies the test in as
  test_neighborhood_sdpa_t279.py into /var/tmp/fasth3/t263/b (a5a774ea17f build), runs
  pytest ::test_edge_order_is_bit_identical, removes the copy. Log:
  /var/log/tt-device-broker/2026-10-08_122603_046.log ; result line T279_EXIT=<rc>.
- Queued behind job 045 (#276).
- Next: read job 046 log. Pass -> cherry-pick 6fcbdc00b24 onto origin/ttp/t48-ltx25-integrated
  in a -land branch, `ttp push --detach`. Fail -> debug.
