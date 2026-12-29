#!/usr/bin/env bash
# Qwen4 35B A3B with up to 1M tokens of context on an RTX 2070 (8 GB), a Ryzen 9 3900X and 32 GB of RAM
# The sizes in MiB fit this card and these files only. What each switch does: docs/tigweld/switches.md
#
#   MODELS=<folder with the gguf files> [BIN=<folder of llama-server>] [FILES=<folder with the side files>] ./run-qwen4.sh [more arguments for llama-server]
#   CTX=131072 for a shorter context, KV=q8_0 for K/V in 8 bits (up to CTX=262144), IMAGES=0 without the image encoder
#
# side files, see scripts/tigweld/README.md. All but the directions are in the folder files next to this script. Without one of them the switches that need it stay off:
#   qwen4-next.gguf    guesses the experts of the next layer
#   qwen4-words.i32    word list for the drafts
#   qwen4-dirs.f32     directions for the split output matrix (needs the word list too). Make it with make_dirs.py
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS="${MODELS:?folder with the gguf files}"
BIN="${BIN:-$HERE/../../build/bin}"
# where a side file is: in FILES, or if that is not set in MODELS or in the folder files next to this script
side() {
  if [ -z "${FILES:-}" ] && [ ! -e "$MODELS/$1" ] && [ -e "$HERE/files/$1" ]; then echo "$HERE/files/$1"; else echo "${FILES:-$MODELS}/$1"; fi
}
NEXT="$(side qwen4-next.gguf)" LIST="$(side qwen4-words.i32)" DIRS="$(side qwen4-dirs.f32)"
MODEL="${MODEL:-$MODELS/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf}"
WORDS="${WORDS:-$MODELS/Qwen4-35B-A3B-ngram-BF16.gguf}"
[ -e "$WORDS" ] || WORDS="$MODELS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
MMPROJ="${MMPROJ:-$MODELS/mmproj-Qwen4-35B-A3B-small.gguf}"   # made with make_mmproj_small.py, needs less card memory
[ -e "$MMPROJ" ] || MMPROJ="$MODELS/mmproj-Qwen4-35B-A3B-BF16.gguf"
KV="${KV:-nvfp4}"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
args=()

# experts: all are in locked RAM (12.6 GiB with the output matrix). The card has a cache of them in its own 868 MiB and in every piece of idle card memory
export LLAMA_MOE_CACHE_IN_GRAPH=0 TIGWELD_MOE_CACHE_BORROW=0
export TIGWELD_MOE_CACHE_ELASTIC=3 TIGWELD_MOE_CACHE_REST=1 TIGWELD_LEND_ALL=1 TIGWELD_ONE_RANGE=1 TIGWELD_SMALL_POOL=1
# free card memory holds experts too, up to 3000 MiB. 300 MiB stay free for the desktop, and all of it goes back after 30 s without a request
export TIGWELD_SPARE_MIB=3000 TIGWELD_SPARE_KEEP_MIB=300 TIGWELD_SPARE_IDLE_S=30
export TIGWELD_HOST_SUM=1

if [ -e "$NEXT" ]; then
  # the CPU reads the experts that it will need into its L3 cache, and the card gets the work of a step in a few launches
  export TIGWELD_MOE_CACHE_NEXT="$NEXT" TIGWELD_MOE_CACHE_NEXT_N=0 TIGWELD_LATE_FILL=1 TIGWELD_L3_READ=1 TIGWELD_HOST_FAST=2
  export TIGWELD_ONE_LAUNCH=1 TIGWELD_HC_HOST=1 TIGWELD_ROUTER_FLAG=1 TIGWELD_ROWS_LATE=1
else
  export TIGWELD_HOST_FAST=1
fi

if [ -e "$LIST" ]; then
  export TIGWELD_DRAFT_VOCAB="$LIST" TIGWELD_DRAFT_VOCAB_N=8192 TIGWELD_DRAFT_VOCAB_SEEN=8192
  if [ -e "$DIRS" ]; then
    # the output matrix stays in RAM, the card has a rough copy
    export TIGWELD_SPLIT_HEAD="$DIRS"
    args+=(-ot '^output\.weight$=CPU')
  fi
fi

# drafts of up to 6 tokens that stop early
export TIGWELD_SPEC_MERGE=1 TIGWELD_SPEC_TRIM=1 TIGWELD_SPEC_STOP=0.28,0.76,0.91 TIGWELD_PLE_DRAFTS=1

# prompts
export TIGWELD_STREAM=1 TIGWELD_PP=1 TIGWELD_RING=1 TIGWELD_PARTS=2048 TIGWELD_PLE_AHEAD=2 TIGWELD_MID_BATCH=768 TIGWELD_MID_ROW=3.5
export TIGWELD_KERNEL_COPY_LARGE=4194304 TIGWELD_POOL_RANGE=1 TIGWELD_PIN_STATE=1

# kernels for 1 to 8 tokens
export TIGWELD_MMVQ_FEW=1 TIGWELD_MMVF_FEW=1 TIGWELD_FEW_COLS=8 TIGWELD_MOE_FEW=1 TIGWELD_MOE_64=1 TIGWELD_MOE_ROWS=8 TIGWELD_MOE_ROWS_WIDE=4
export TIGWELD_Q8_SHARE=1 TIGWELD_HC_FUSE=1 TIGWELD_GDN_FUSE=2 TIGWELD_ATTN_FUSE=1 TIGWELD_FATTN_GQA=1
export TIGWELD_ROUTER_FUSE=1 TIGWELD_ROUTER_HOST=1 TIGWELD_SHEXP_EARLY=1 TIGWELD_SHEXP_GAP=1 TIGWELD_SHEXP_FUSE=1

# launches, copies and sampling
export TIGWELD_LATE_SYNC=1 TIGWELD_KERNEL_COPY=65536 TIGWELD_COPY_MERGE=1 TIGWELD_GRAPH_ARENAS=16 TIGWELD_KV_PAD=4096 TIGWELD_KEEP_ROWS=20
export TIGWELD_FAST_TOP_K=1 TIGWELD_DEVICE_TOP_K=40

# long chats: all K/V are in RAM, the card keeps the last 1024 cells and the blocks that were used last. From 64K tokens on the index is searched in a 4-bit copy
export TIGWELD_QSA_ONE=1 TIGWELD_QSA_SELECT=1 TIGWELD_QSA_SCAN=1 TIGWELD_KV_SLOTS=4096 TIGWELD_KPOOL_PACK=1 TIGWELD_KPOOL_LISTS=1
# RAM: the word table is read from its file. Saved chats make room for the chat that grows, a request that does not fit gets an error
export TIGWELD_LAZY_MIN_MIB=512 TIGWELD_RAM_KEEP_MIB=3000 TIGWELD_KV_RAM_MIN_MIB=1024
# a chat that its client has just shortened is not saved again, the next prompt keeps the tokens that the model wrote
export TIGWELD_SKIP_COMPACTED=1 TIGWELD_KEEP_SPLITS=1

# images: the weights of the encoder stay in the file, it uses card memory only while it reads an image
if [ "${IMAGES:-1}" = 1 ] && [ -e "$MMPROJ" ]; then
  export TIGWELD_MMPROJ_HOST=2
  args+=(--mmproj "$MMPROJ")
fi

exec "$BIN/llama-server" -m "$MODEL" --ple "$WORDS" "${args[@]}" \
  --fit off -ngl 99 -cmoe -lm none -c "${CTX:-1048576}" -np 1 --kv-unified -fa on -ub 4096 -b 4096 --spec-draft-n-ubatch 2048 \
  -ctk "$KV" -ctv "$KV" -ctkd "$KV" -ctvd "$KV" --moe-cache-mib 868 --moe-cache-cpu-share 0.90 \
  --spec-type draft-mtp --spec-draft-n-max 6 --spec-draft-sampling probabilistic \
  --checkpoint-min-step 2048 --cache-ram "${CACHE_RAM_MB:-4096}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
