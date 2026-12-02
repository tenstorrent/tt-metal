import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import combine_relay_model as m


def trial(name, patch, seeds=6):
    orig = {}
    for (cls, attr), fn in patch.items():
        orig[(cls, attr)] = getattr(cls, attr)
        setattr(cls, attr, fn(getattr(cls, attr)))
    fails = []
    for seed in range(seeds):
        try:
            m.Sim(m.Topo(8, 4, True, True), Dr=1, depth=1, seed=seed, delay=(1, 40), step_bound=20000).run()
        except m.Fail as e:
            fails.append(str(e)[:90])
    for k, v in orig.items():
        setattr(k[0], k[1], v)
    print(f"{name}: {len(fails)}/{seeds} caught; e.g. {fails[:1]}")


# 1. returner exits without waiting for FINs / returns
def no_ret_wait(step):
    def s(self):
        if self.phase == "ret_end":
            self.exited = True
            self.phase = "exit"
            return
        return step(self)

    return s


trial("returner exits early", {(m.Port, "step"): no_ret_wait})


# 2. source exits without waiting hop credits
def no_rdrain(step):
    def s(self):
        if self.phase == "rdrain":
            self.phase = "drain"
            return
        return step(self)

    return s


trial("source skips hop-credit drain", {(m.Port, "step"): no_rdrain})


# 3. relay port does not wait for FINs
def no_relay_end(step):
    def s(self):
        if self.phase == "relay_end":
            self.phase = "ret_end"
            return
        return step(self)

    return s


trial("relay skips FIN wait", {(m.Port, "step"): no_relay_end})


# 4. no service in drain
def no_service_drain(step):
    def s(self):
        if self.phase == "drain":
            ok = all(self.cred.get((h, o), 0) == n for (h, o), n in self.used.items()) and all(
                x in self.layout_rx for x in self.src_ports
            )
            if ok:
                self.phase = "relay_end"
            return
        return step(self)

    return s


trial("drain without service", {(m.Port, "step"): no_service_drain})


# 5. relay forwards during its barrier wait
def svc_early(service):
    def s(self):
        bar = self.bar
        self.bar = 10**9
        try:
            return service(self)
        finally:
            self.bar = bar

    return s


def bar_wait_service(step):
    def s(self):
        if self.phase == "bar_wait":
            self.service()
        return step(self)

    return s


trial("relay forwards before barrier", {(m.Port, "service"): svc_early, (m.Port, "step"): bar_wait_service})


# 6. sources skip the barrier
def no_bar(step):
    def s(self):
        if self.phase == "bar_wait":
            self.phase = "main"
            return
        return step(self)

    return s


trial("no barrier wait", {(m.Port, "step"): no_bar})
