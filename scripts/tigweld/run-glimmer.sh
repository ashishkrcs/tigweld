#!/usr/bin/env bash
# Muse Glimmer 1.5 30B with 400K tokens of context on an RTX 2070 (8 GB), a Ryzen 9 3900X and 32 GB of RAM
# The sizes in MiB fit this card and these files only. What each switch does: docs/tigweld/switches.md
#
#   MODELS=<folder with the gguf files> [BIN=<folder of llama-server>] [FILES=<folder with the side files>] ./run-glimmer.sh [more arguments for llama-server]
#
# side files, see scripts/tigweld/README.md. Without one of them the switches that need it stay off:
#   glimmer-words.i32   word list for the drafts and for the split output matrix
#   glimmer-dirs.f32    directions for the split output matrix. These two only work together
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS="${MODELS:?folder with the gguf files}"
BIN="${BIN:-$HERE/../../build/bin}"
FILES="${FILES:-$MODELS}"
MODEL="${MODEL:-$MODELS/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf}"
DRAFT="${DRAFT:-$MODELS/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf}"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cpu='blk\.\d+\.ffn_(up|gate|down)\.weight=CPU'

# the feed-forward weights are split between the card and the CPU: some stay in RAM, some go over PCIe in each step, some use free chat memory
export TIGWELD_FFN_CPU_MIB=3600 TIGWELD_FFN_LEND=1 TIGWELD_FFN_RING=1 TIGWELD_FFN_AHEAD=8 TIGWELD_FFN_TAIL_MIB=192 TIGWELD_FFN_INP_LAYERS=5
export TIGWELD_FFN_ROWS=3:3,4:50,5:26,6:6,7:4,8:11

if [ -e "$FILES/glimmer-words.i32" ]; then
  export TIGWELD_DRAFT_VOCAB="$FILES/glimmer-words.i32" TIGWELD_DRAFT_VOCAB_N=12288 TIGWELD_DRAFT_VOCAB_SEEN=4096
  if [ -e "$FILES/glimmer-dirs.f32" ]; then
    # the output matrix stays in RAM, the card has a rough copy. So 420 MiB more of the feed-forward weights fit on the card
    export TIGWELD_FFN_CPU_MIB=3180 TIGWELD_SPLIT_HEAD="$FILES/glimmer-dirs.f32" TIGWELD_SPLIT_HEAD_CUT=10 TIGWELD_SPLIT_HEAD_MARGIN=3
    cpu="$cpu,^output\\.weight\$=CPU"
  fi
fi

# drafts of up to 7 tokens, as long as the next one is worth its time. The numbers are ms per step with 1 to 8 tokens on this PC
export TIGWELD_BLOCK_VERIFY=1 TIGWELD_SPEC_TRIM=1 TIGWELD_SPEC_LAZY_CLONE=1
export TIGWELD_SPEC_ADAPTIVE=1 TIGWELD_SPEC_ADAPTIVE_CURVE=60,60.6,61.6,63.4,68.3,73.8,79.5,84.5 TIGWELD_SPEC_ADAPTIVE_MARGIN=1.2

# kernels
export TIGWELD_MMVQ_WIDE=1 TIGWELD_MMVQ_FEW=1 TIGWELD_MMVF_FEW=1 TIGWELD_CPU_FEW=1 TIGWELD_FEW_COLS=8 TIGWELD_Q8_SHARE=1
export TIGWELD_FATTN_Q4=2 TIGWELD_MASK_LENS=1 TIGWELD_KV_PAD=4096

# launches, copies and sampling. GGML_CUDA_DISABLE_GRAPHS is a switch of llama.cpp
export TIGWELD_LATE_SYNC=1 TIGWELD_KERNEL_COPY=262144 TIGWELD_COPY_MERGE=1 TIGWELD_GRAPH_ARENAS=16
export TIGWELD_FAST_TOP_K=1 TIGWELD_DEVICE_TOP_K=64 GGML_CUDA_DISABLE_GRAPHS=1

# a new chat takes the common start of a saved one, a chat that its client has just shortened is not saved again
export TIGWELD_CKPT_SYSTEM=4096 TIGWELD_SKIP_COMPACTED=1 TIGWELD_KEEP_SPLITS=1
# a request with max_tokens from 4096 to 8192, without tools and without the cache key of a chat is background work: it gives way to a chat, then it goes on. The limits fit the long side requests of the agent that we use, for another one set BACKGROUND=<min>-<max>. BACKGROUND=0: off
export TIGWELD_BACKGROUND="${BACKGROUND:-4096-8192}"

exec "$BIN/llama-server" -m "$MODEL" \
  --fit off -ngl 99 -c 400128 -np 1 -fa on -t 12 -ub 512 -b 512 -ctk q4_0 -ctv q4_0 -ot "$cpu" \
  --spec-draft-model "$DRAFT" --spec-draft-ngl 99 --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --spec-draft-sampling probabilistic --spec-draft-n-ubatch 32 -ctkd q8_0 -ctvd q8_0 -otd '^selector_(predecessor|successor)\.weight$=CUDA0_Mapped' \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 --cache-ram 4096 --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
