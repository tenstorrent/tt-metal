"""ssx.py FILE|- [PORT]: send a Python snippet to the ssport control port (run ON the server host) and print the result."""
import socket
import sys

code = sys.stdin.read() if sys.argv[1] == "-" else open(sys.argv[1]).read()
port = int(sys.argv[2]) if len(sys.argv) > 2 else 18990
s = socket.create_connection(("127.0.0.1", port), timeout=None)
s.sendall((code + "\n#<<END>>\n").encode())
s.shutdown(socket.SHUT_WR)
out = b""
while True:
    d = s.recv(1 << 20)
    if not d:
        break
    out += d
sys.stdout.write(out.decode())
