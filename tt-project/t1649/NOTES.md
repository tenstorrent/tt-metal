# t1649: the proven stop path (task 1639, `STOPPATH: ok ecd815daadbf`) into the Beanfield lanes' job bodies and drivers

State at 08:55 EST 12-09 (run 6277):
- Drivers: `diff -u t1593/drive_flash1593.py t1598/drive_flash1598.py` applied to the three lane drivers; the patched
  copies wait in /home/smarton/fasth3/data/t1649/drive_flash15{88,93,94}.py (py_compile ok). Not yet in the repo folders.
- Job bodies: /home/smarton/fasth3/data/t1649/port.py ports job1598.sh's loop into job15{88,93,94}.sh (stop file first,
  SIGTERM at 4 s only if caught, SIGUSR1 at 8 s, no SIGKILL, no `timeout -k`; a `stop <tag>` mode; exit codes unchanged).
- Next: finish port.py (helpers), copy bodies and drivers into t1588/t1593/t1594, commit; dry1649.sh per lane through
  fasth3-cpu; restage1649.sh per lane under its `ttp lock` (all three locks were busy at 08:45 EST: detached chains).
