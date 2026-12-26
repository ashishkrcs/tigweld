#!/usr/bin/env python3
# Makes the table iq2_scale_pairs in ggml/src/ggml-cuda/mmq-load-tiles.cuh.
# IQ2_XS and IQ2_S store groups of 16 values g*s/8 with g = 8, 25, 43 and an odd scale s = 1..31. The table puts two groups in one int8 block with one scale.
# Entry (index: byte with both scales): bytes 0-2 and 3-5 = int8 values for g = 8, 25, 43 in group 0 and 1, bytes 6-7 = scale (FP16).
import numpy as np

G = np.array([8.0, 25.0, 43.0])
W = np.array([0.54, 0.30, 0.16])  # how often the three values occur


def entry(s0: int, s1: int) -> int:
    v = np.outer([s0, s1], G) / 8
    q = np.rint(v / (v.max() / np.linspace(40, 127.49, 20000))[:, None, None])
    q = np.unique(q[q.max((1, 2)) <= 127], axis=0)
    d = ((W * q * v).sum((1, 2)) / (W * q * q).sum((1, 2))).astype(np.float16)
    err = (W * (v - d.astype(np.float64)[:, None, None] * q) ** 2).sum((1, 2))
    i = err.argmin()
    assert q[i].min() >= 1
    return int.from_bytes(q[i].astype(np.uint8).tobytes() + d[i].tobytes(), "little")


table = [entry(2 * (i % 16) + 1, 2 * (i // 16) + 1) for i in range(256)]
for i in range(0, 256, 4):
    print("    " + ", ".join(f"0x{x:016x}" for x in table[i:i + 4]) + ",")
