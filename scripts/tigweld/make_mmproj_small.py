#!/usr/bin/env python3
"""Rewrites the image encoder file of Qwen4 so that it needs less card memory while it runs: make_mmproj_small.py <in.gguf> <out.gguf>

- The joined Q, K and V weights are split, so the joined result does not stay in memory during the attention.
- The weights of the projector go from BF16 to F16. A card without BF16 makes an FP32 copy of a BF16 weight, 81 and 36 MiB for these two.
  The layers stay in BF16: with F16 weights the activations are rounded to F16 too, and that error grows over the 27 layers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    reader = gguf.GGUFReader(sys.argv[1])
    writer = gguf.GGUFWriter(sys.argv[2], reader.fields["general.architecture"].contents())
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        writer.add_key_value(name, field.contents(), field.types[0], field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None)

    worst = 0.0
    for tensor in reader.tensors:
        data, dtype = tensor.data, tensor.tensor_type
        if dtype == gguf.GGMLQuantizationType.BF16 and tensor.name.startswith("mm."):
            exact = gguf.quants.dequantize(data, dtype).astype(np.float32)
            data, dtype = exact.astype(np.float16), gguf.GGMLQuantizationType.F16
            if not np.isfinite(data).all():
                raise SystemExit(f"{tensor.name} has values that do not fit in F16")
            worst = max(worst, float(np.sqrt(((exact - data)**2).sum() / (exact**2).sum())))
        if ".attn_qkv." in tensor.name:
            for part, letter in zip(np.split(data, 3), "qkv"):
                writer.add_tensor(tensor.name.replace("attn_qkv", "attn_" + letter), part, raw_dtype=dtype)
        else:
            writer.add_tensor(tensor.name, data, raw_dtype=dtype)
    print(f"largest relative error of a weight: {worst:.1e}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
