from collections import defaultdict

NX, NY = 17, 12


def _route(noc, s, d):
    """Directed links ((x, y), dir) of a route on noc from s to d (NoC0 coordinates)."""
    links = []
    x, y = s
    if noc == 0:
        while x != d[0]:
            links.append(((x, y), "E"))
            x = (x + 1) % NX
        while y != d[1]:
            links.append(((x, y), "S"))
            y = (y + 1) % NY
    else:
        while y != d[1]:
            links.append(((x, y), "N"))
            y = (y - 1) % NY
        while x != d[0]:
            links.append(((x, y), "W"))
            x = (x - 1) % NX
    return links


class Load:
    def __init__(self):
        self.link = [defaultdict(int), defaultdict(int)]
        self.niu_in = [defaultdict(int), defaultdict(int)]
        self.niu_out = [defaultdict(int), defaultdict(int)]

    def add(self, noc, src, dst, b, sign=1):
        for l in _route(noc, src, dst):
            self.link[noc][l] += sign * b
        self.niu_in[noc][dst] += sign * b
        self.niu_out[noc][src] += sign * b

    def peak(self):
        vals = [0]
        for n in (0, 1):
            vals += list(self.link[n].values()) + list(self.niu_in[n].values()) + list(self.niu_out[n].values())
        return max(vals)

    def summary(self):
        out = {}
        for n in (0, 1):
            out[f"noc{n}_link"] = max(self.link[n].values(), default=0)
            out[f"noc{n}_in"] = max(self.niu_in[n].values(), default=0)
            out[f"noc{n}_out"] = max(self.niu_out[n].values(), default=0)
        return out
