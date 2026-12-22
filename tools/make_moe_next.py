#!/usr/bin/env python3
# writes the maps for TIGWELD_MOE_CACHE_NEXT: make_moe_next.py <dir with W<il>.npy> <out.gguf> [type]
# W<il>.npy: F32 [n_embd + 1, n_expert], the last row is the bias
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gguf-py"))
import gguf  # noqa: E402

qtype = gguf.GGMLQuantizationType[sys.argv[3] if len(sys.argv) > 3 else "Q8_0"]
writer = gguf.GGUFWriter(sys.argv[2], "moe-next")
for name in sorted(os.listdir(sys.argv[1]), key=lambda n: int((re.findall(r"\d+", n) or ["0"])[0])):
    m = re.fullmatch(r"W(\d+)\.npy", name)
    if not m:
        continue
    w = np.load(os.path.join(sys.argv[1], name)).astype(np.float32)
    writer.add_tensor(f"moe_next.{m[1]}.weight", gguf.quants.quantize(np.ascontiguousarray(w[:-1].T), qtype), raw_dtype=qtype)
    writer.add_tensor(f"moe_next.{m[1]}.bias", w[-1].copy())
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
