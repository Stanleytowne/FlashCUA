"""Aggregate a compact CUDA activity trace. Times are sums of kernel durations, not wall time."""

import collections, gzip, json, sys, re

with gzip.open(sys.argv[1], "rt") as f:
    kernels = sorted(json.load(f), key=lambda e: e[1])


def key(name):
    for pattern, label in [
        (r"(?i)gdn|delta.rule|delta_rule|causal_conv", "gdn"),
        (r"(?i)expert|moe|routed|activate|topk|router|fused_gate", "experts"),
        (r"(?i)hc_|hyperconnection", "hc"),
        (r"(?i)qsa|flash_fwd|attn|attention|indexer|kv_cache", "attn"),
        (r"(?i)gemv|gemm|matmul|cutlass", "linear"),
        (r"(?i)sample|argmax|reject|greedy|logit", "sampler"),
    ]:
        if re.search(pattern, name):
            return label
    return "other"


totals = collections.Counter()
times = collections.Counter()
counts = collections.Counter()
for name, t, dt in kernels:
    totals[key(name)] += dt
    times[name] += dt
    counts[name] += 1
print(len(kernels), "kernels, ms", round(sum(times.values()) / 1e3, 1))
print({k: round(v / 1e3, 1) for k, v in totals.most_common()})
for k, us in times.most_common(32):
    print("%8.2fms %6dx %8.2fus" % (us / 1e3, counts[k], us / counts[k]), k[:110])
