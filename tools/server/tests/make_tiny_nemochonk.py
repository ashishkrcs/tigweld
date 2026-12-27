#!/usr/bin/env python3
# make_tiny_nemochonk.py <vocab.gguf> <out.gguf> [strength]: a NemoChonk model of 1 MiB with random weights, for tests of the server on the processor
# the vocabulary must have 512 tokens, for example stories260K
# the next token is mostly a fixed function of the last one, so the drafts of its MTP layer are often right, and the context changes it sometimes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
import gguf  # noqa: E402

vocab, out = sys.argv[1], sys.argv[2]
strength = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35

A = "nemochonk"
N, V = 64, 512           # width, vocabulary
TRUNK, TOTAL = 5, 6      # blocks, with the MTP block
ATTN = {1, 3, 5}         # blocks with attention, the others are recurrent
MOE = {1, 2, 3, 5}
HEADS, HEAD = 4, 16
IDX_HEADS, IDX_HEAD, TOP_K = 2, 16, 256
GROUPS, STATE, REFL, CONV = 2, 128, 3, 4
EXPERTS, USED, FF_EXP, LATENT, FF = 8, 2, 32, 16, 128

rng = np.random.default_rng(1)
w = gguf.GGUFWriter(out, A)

r = gguf.GGUFReader(vocab)
for k, f in r.fields.items():
    if k.startswith("tokenizer."):
        t = f.types[0]
        w.add_key_value(k, f.contents(), t, sub_type=f.types[-1] if t == gguf.GGUFValueType.ARRAY else None)
n_vocab = len(r.fields["tokenizer.ggml.tokens"].data)
assert n_vocab == V, n_vocab

w.add_name("NemoChonk tiny")
w.add_block_count(TOTAL)
w.add_context_length(65536)
w.add_embedding_length(N)
w.add_vocab_size(V)
w.add_array(f"{A}.feed_forward_length", [0 if i in MOE else FF for i in range(TOTAL)])
w.add_uint32(f"{A}.attention.head_count", HEADS)
w.add_array(f"{A}.attention.head_count_kv", [1 if i in ATTN else 0 for i in range(TOTAL)])
w.add_float32(f"{A}.rope.freq_base", 10000.0)
w.add_float32(f"{A}.attention.layer_norm_rms_epsilon", 1e-5)
w.add_float32(f"{A}.attention.layer_norm_epsilon", 1e-6)
w.add_uint32(f"{A}.attention.key_length", HEAD)
w.add_uint32(f"{A}.attention.value_length", HEAD)
w.add_uint32(f"{A}.nextn_predict_layers", TOTAL - TRUNK)
w.add_uint32(f"{A}.expert_count", EXPERTS)
w.add_uint32(f"{A}.expert_used_count", USED)
w.add_uint32(f"{A}.expert_shared_count", 1)
w.add_array(f"{A}.expert_feed_forward_length", [FF_EXP if i in MOE else 0 for i in range(TOTAL)])
w.add_float32(f"{A}.expert_weights_scale", 3.16)
w.add_bool(f"{A}.expert_weights_norm", True)
w.add_uint32(f"{A}.expert_gating_func", 2)
w.add_uint32(f"{A}.moe_latent_size", LATENT)
w.add_uint32(f"{A}.attention.indexer.head_count", IDX_HEADS)
w.add_uint32(f"{A}.attention.indexer.key_length", IDX_HEAD)
w.add_uint32(f"{A}.attention.indexer.top_k", TOP_K)
w.add_uint32(f"{A}.ssm.conv_kernel", CONV)
w.add_uint32(f"{A}.ssm.group_count", GROUPS)
w.add_uint32(f"{A}.ssm.state_size", STATE)
w.add_uint32(f"{A}.ssm.time_step_rank", GROUPS)
w.add_uint32(f"{A}.ssm.inner_size", 64*GROUPS)
w.add_string(f"{A}.router_bias_space", "score")
w.add_uint32(f"{A}.hyper_connection.count", 3)


def add(name, *shape, scale=None, value=None):
    # shape is in the order of ggml, the first one changes fastest
    x = value if value is not None else rng.normal(0, scale if scale is not None else 1/np.sqrt(shape[0]), shape[::-1])
    w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32).reshape(shape[::-1]))


def ones(name, n):
    add(name, n, value=np.ones(n))


def zeros(name, n):
    add(name, n, value=np.zeros(n))


embd = rng.normal(0, 1, (V, N))
head = rng.normal(0, 0.02, (V, N))
normal = np.arange(3, V)
for a in (1.0, 0.9):  # two likely tokens after each one
    head[rng.permutation(normal)] += a*embd[normal]/np.sqrt(N)
add("token_embd.weight", N, V, value=embd)
add("output.weight", N, V, value=head)
ones("output_norm.weight", N)
third = np.full(3, 1/3)
add("hc_head_read.weight", 3, value=third)

for i in range(TOTAL):
    b = f"blk.{i}."
    draft = i >= TRUNK
    ones(b + "attn_norm.weight", N)
    if draft:
        # the embedding of the token, and a little of the state of the trunk
        proj = np.concatenate([np.eye(N), rng.normal(0, 0.2/np.sqrt(N), (N, N))], axis=1)
        add(b + "nextn.eh_proj.weight", 2*N, N, value=proj)
        for n in ("enorm", "hnorm", "shared_head_norm"):
            ones(b + f"nextn.{n}.weight", N)
    parts = [] if draft else ["attn", "ffn"] + (["moe"] if i in MOE else [])
    for p in parts:
        add(b + f"hc_{p}_read.weight", 3, value=third)
        if p != "moe":
            add(b + f"hc_{p}_write.weight", 3, value=np.full(3, strength))
            add(b + f"hc_{p}_mix.weight", 3, 3, value=np.eye(3))

    if i in ATTN:
        add(b + "attn_q.weight", N, HEAD*HEADS)
        add(b + "attn_k.weight", N, HEAD)
        add(b + "attn_v.weight", N, HEAD)
        add(b + "attn_output.weight", HEAD*HEADS, N)
        ones(b + "indexer.q_norm.weight", N)
        zeros(b + "indexer.q_norm.bias", N)
        ones(b + "indexer.k_norm.weight", IDX_HEAD)
        zeros(b + "indexer.k_norm.bias", IDX_HEAD)
        add(b + "indexer.attn_q_b.weight", N, IDX_HEAD*IDX_HEADS)
        add(b + "indexer.attn_k.weight", N, IDX_HEAD)
        add(b + "indexer.proj.weight", N, IDX_HEADS)
    else:
        d, v = STATE*GROUPS, 64*GROUPS
        add(b + "attn_q.weight", N, d)
        add(b + "attn_k.weight", N, d*REFL)
        add(b + "attn_v.weight", N, v*REFL)
        add(b + "attn_output.weight", v, N)
        add(b + "attn_gate.weight", N, v)
        conv = np.zeros((d + REFL*(d + v), CONV))
        conv[:, -1] = 1
        add(b + "ssm_conv1d.weight", CONV, d + REFL*(d + v), value=conv + rng.normal(0, 0.1, conv.shape))
        add(b + "ssm_alpha.weight", N, GROUPS)
        add(b + "ssm_beta.weight", N, GROUPS*REFL)
        zeros(b + "ssm_a.weight", GROUPS)
        zeros(b + "ssm_dt.bias", GROUPS)
        ones(b + "ssm_norm.weight", v)

    ones(b + "ffn_norm.weight", N)
    if i in MOE:
        ones(b + "ffn_pre_exp_norm.weight", N)
        add(b + "ffn_gate_inp.weight", N, EXPERTS)
        zeros(b + "exp_probs_b.bias", EXPERTS)
        add(b + "ffn_latent_down.weight", N, LATENT)
        add(b + "ffn_latent_up.weight", LATENT, N)
        ones(b + "ffn_routed_norm.weight", LATENT)
        add(b + "ffn_up_exps.weight", LATENT, FF_EXP, EXPERTS)
        add(b + "ffn_down_exps.weight", FF_EXP, LATENT, EXPERTS)
        add(b + "ffn_up_shexp.weight", N, FF_EXP)
        add(b + "ffn_down_shexp.weight", FF_EXP, N)
    else:
        add(b + "ffn_up.weight", N, FF)
        add(b + "ffn_down.weight", FF, N)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(out, Path(out).stat().st_size, "bytes")
