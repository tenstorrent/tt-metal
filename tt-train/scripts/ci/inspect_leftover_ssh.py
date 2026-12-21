#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Debug only: say why the ssh that mpirun started is still running after mpirun exited.

Run it after mpirun has returned. It compares both ends of the leftover connection, then kills
that ssh and checks whether the Galaxy host answers. It does nothing if no ssh was left behind.
"""
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time

STATES = "? ESTAB SYN_SENT SYN_RECV FIN_WAIT1 FIN_WAIT2 TIME_WAIT CLOSE CLOSE_WAIT LAST_ACK LISTEN CLOSING".split()


def log(msg):
    print(f"[ssh-report] {msg}", flush=True)


def ip_text(family, raw):
    if family == socket.AF_INET:
        return socket.inet_ntoa(raw[:4])
    return socket.inet_ntop(family, raw).replace("::ffff:", "")


def tcp_sockets():
    """All TCP sockets with the kernel's view of recent traffic (same data as `ss -ti`, no root needed)."""
    found = []
    for family in (socket.AF_INET, socket.AF_INET6):
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 4) as nl:
            request = struct.pack("=BBBxI48x", family, socket.IPPROTO_TCP, 2, 0xFFFFFFFF)
            nl.sendall(struct.pack("=IHHII", 16 + len(request), 20, 0x301, 1, 0) + request)
            done = False
            while not done:
                buf = nl.recv(1 << 18)
                while buf:
                    size, kind = struct.unpack_from("=IH", buf)
                    if kind in (2, 3):  # error or end of list
                        done = True
                        break
                    msg, buf = buf[16:size], buf[(size + 3) & ~3 :]
                    sport, dport = struct.unpack_from("!HH", msg, 4)
                    s = dict(state=STATES[msg[1]], unsent_or_unacked=struct.unpack_from("=I", msg, 60)[0])
                    s.update(unread=struct.unpack_from("=I", msg, 56)[0], inode=struct.unpack_from("=I", msg, 68)[0])
                    s.update(local=(ip_text(family, msg[8:24]), sport), peer=(ip_text(family, msg[24:40]), dport))
                    attrs = msg[72:]
                    while len(attrs) >= 4:
                        n, t = struct.unpack_from("=HH", attrs)
                        if t == 2 and n >= 108:  # struct tcp_info
                            info = attrs[4:n]
                            s["resends"] = info[2]
                            s["last_sent_s"], _, s["last_received_s"] = (
                                v // 1000 for v in struct.unpack_from("=III", info, 44)
                            )
                        attrs = attrs[max((n + 3) & ~3, 4) :]
                    found.append(s)
    return found


def show(s):
    extra = " ".join(f"{k}={s[k]}" for k in s if k not in ("state", "local", "peer", "inode"))
    return f"{s['state']} {s['local'][0]}:{s['local'][1]} -> {s['peer'][0]}:{s['peer'][1]} {extra}"


def remote(client_ip, client_port):
    """Runs on the Galaxy host: find the other end of that connection."""
    my_ip, my_port, _, sshd_port = os.environ["SSH_CONNECTION"].split()
    others = [
        s
        for s in tcp_sockets()
        if s["local"][1] == int(sshd_port)
        and s["peer"][1] != int(my_port)
        and s["state"] not in ("LISTEN", "TIME_WAIT")
    ]
    nat = my_ip != client_ip
    log(f"galaxy: address translation between the two machines: {'yes' if nat else 'no'} (seen as {my_ip})")
    match = [s for s in others if nat or s["peer"] == (client_ip, client_port)]
    for s in others:
        log(f"galaxy: {'other end' if s in match else 'unrelated'}: {show(s)}")
    if not match:
        verdict = "LOST: the Galaxy side has already closed this connection, but ssh here was never told"
    elif any(s.get("resends") or s["state"] not in ("ESTAB", "FIN_WAIT2") for s in match):
        verdict = "LOST: the Galaxy side is sending, but nothing gets through to ssh here"
    else:
        verdict = "HELD OPEN: the connection still works; a process on the Galaxy host keeps the session open"
    log("galaxy: processes:")
    ps = subprocess.run(["ps", "-eo", "pid,ppid,user,etime,args", "--forest"], capture_output=True, text=True)
    lines = [l[:180] for l in ps.stdout.splitlines() if not re.search(r"\]$|ps -eo|python3 - remote", l)]
    print("\n".join(lines[-40:]), flush=True)
    log(f"VERDICT {verdict}")


def leftover():
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            args = open(f"/proc/{pid}/cmdline").read().split("\0")[:-1]
        except OSError:
            continue
        if args and args[0] == "/usr/bin/ssh" and "/prted " in " ".join(args):
            yield int(pid), args


def inspect(pid, args):
    i = 1
    while args[i].startswith("-"):  # skip ssh's options; the first other word is the host
        i += 2 if args[i] in ("-o", "-F", "-l", "-p", "-i") else 1
    options, host = args[1:i], args[i]
    state = re.search(r"State:\s+(.*)", open(f"/proc/{pid}/status").read())[1]
    waiting = open(f"/proc/{pid}/wchan").read()
    log(f"runner: ssh pid {pid} to {host}, process state {state}, waiting in {waiting}")
    inodes = {os.readlink(f"/proc/{pid}/fd/{fd}") for fd in os.listdir(f"/proc/{pid}/fd")}
    mine = [s for s in tcp_sockets() if f"socket:[{s['inode']}]" in inodes]
    for s in mine:
        log(f"runner: {show(s)}")
    if not mine:
        log("VERDICT SSH STUCK: it has no network connection any more")
    elif mine[0]["state"] != "ESTAB" or mine[0]["unread"]:
        log("VERDICT SSH STUCK: the Galaxy side's data or goodbye arrived, but ssh did not act on it")
    else:
        fresh = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
        ip, port = mine[0]["local"]
        with open(__file__) as me:
            subprocess.run(
                ["ssh", *options, *fresh, host, f"python3 - remote {ip} {port}"], stdin=me, timeout=30, check=True
            )
    os.kill(pid, signal.SIGTERM)
    time.sleep(3)
    after = [s for s in tcp_sockets() if mine and (s["local"], s["peer"]) == (mine[0]["local"], mine[0]["peer"])]
    if not after:
        answer = "the Galaxy host answered, so the network path still works"
    elif after[0]["state"] == "FIN_WAIT1":
        answer = "no answer from the Galaxy host, so packets on this connection are being dropped"
    else:
        answer = "the Galaxy host answered but has not closed its side"
    log(f"runner: 3 s after killing ssh: {answer}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["remote"]:
        remote(sys.argv[2], int(sys.argv[3]))
    else:
        for found in list(leftover()):
            try:
                inspect(*found)
            except Exception as e:  # a debug aid must never fail the test
                log(f"could not finish: {e!r}")
