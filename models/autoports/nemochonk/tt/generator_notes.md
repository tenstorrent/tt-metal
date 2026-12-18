# Generator validation

Started 2026-12-18 01:47 UTC. Estimate 1.0 agent hour for orchestration and
CPU contract tests, 0.5 for integration on the queue. TT interfaces and
cache policy are in README.md. The device runtime is loaded only for a
real TT instance. The injected runtime and model used by CPU tests do
not open boards. For steady sampling the control budget is two CQ0 trace
submissions followed by a nonblocking read of one 128-byte token page and
one completion event. The page table costs up to 2 MiB at 16×1M and is
uploaded on reload commands only. Compare the traced device time against
serving step time after the model is integrated.
