#!/usr/bin/env bash
# Mistral 5 Nano (NemoChonk-Nano 95B A7B) with 1M tokens of context on an RTX 2070 (8 GB), a Ryzen 9 3900X, 32 GB of RAM and an NVMe SSD
# The sizes in MiB fit this card and these files only. What each switch does: docs/tigweld/switches.md
#
#   MODELS=<folder with the gguf files> [BIN=<folder of llama-server>] [FILES=<folder with the side files>] ./run-nano.sh [more arguments for llama-server]
#   CTX=131072, CTX=262144 or CTX=409600 for a shorter context, POOL=<MiB of RAM for experts>, KEEP=<MiB of RAM that stay free for other programs>
#   CHATS=<folder> keeps chats on the SSD, IMAGES=0 without the image encoder, TEMPLATE=<file> for another chat template
#
# side files, see scripts/tigweld/README.md. The word list and the routers are in the folder files next to this script. Without one of them the switches that need it stay off:
#   NemoChonk-Nano-draft-IQ2_S.gguf   the draft layer, without it there are no drafts
#   nano-words.i32                    word list for the drafts
#   nano-dirs.f32                     directions for the split output matrix (needs the word list too). Make it with make_dirs.py
#   nano-router-bf16.gguf             the routers in BF16
#   nano.heat                         which experts were used most. The server writes it when it stops
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS="${MODELS:?folder with the gguf files}"
BIN="${BIN:-$HERE/../../build/bin}"
# where a side file is: in FILES, or if that is not set in MODELS or in the folder files next to this script
side() {
  if [ -z "${FILES:-}" ] && [ ! -e "$MODELS/$1" ] && [ -e "$HERE/files/$1" ]; then echo "$HERE/files/$1"; else echo "${FILES:-$MODELS}/$1"; fi
}
LIST="$(side nano-words.i32)" DIRS="$(side nano-dirs.f32)" ROUTER="$(side nano-router-bf16.gguf)"
MODEL="${MODEL:-$MODELS/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf}"
DRAFT="${DRAFT:-$(side NemoChonk-Nano-draft-IQ2_S.gguf)}"
MMPROJ="${MMPROJ:-$MODELS/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# tokens per batch and MiB on the card for the experts of a batch
CTX="${CTX:-1048576}"
case "$CTX" in
  131072) UB="${UB:-4096}" SCRATCH="${SCRATCH:-860}" ;;
  262144) UB="${UB:-2048}" SCRATCH="${SCRATCH:-780}" ;;
  409600 | 1048576) UB="${UB:-4096}" SCRATCH="${SCRATCH:-650}" ;;
  *) echo "CTX has to be 131072, 262144, 409600 or 1048576" >&2; exit 1 ;;
esac
model=(-m "$MODEL") args=()

# chat memory: the card has room for a chat of 400K tokens. In a longer chat the newer keys and values are in RAM and the card reads them there, 3.7 GiB in a chat of 1M tokens
export TIGWELD_KV_DEVICE_CELLS="${CELLS:-400640}"

# experts: the most used ones are on the card, the next ones in pinned RAM, the rest is read from the SSD. The RAM part gives memory back when other programs need it
export TIGWELD_MOE_STORE_MIB="${POOL:-22016}" TIGWELD_MOE_STORE_KEEP_MIB="${KEEP:-2048}" TIGWELD_MOE_STORE_AHEAD=2 TIGWELD_MOE_STORE_HALF_LIVES=64,8192,1024
export TIGWELD_MOE_STORE_HEAT="${HEAT:-${FILES:-$MODELS}/nano.heat}"
# RAM: the last large batch of a prompt spares the experts that the answer will probably need, then the 600 most used ones that are missing come back. Experts that are on the card too leave the RAM first
export TIGWELD_MOE_STORE_TWICE=0 TIGWELD_MOE_STORE_LAST=1 TIGWELD_MOE_STORE_REFILL=600 TIGWELD_MOE_STORE_MOVE=1 TIGWELD_MOE_STORE_CHUNK_MIB=128 TIGWELD_MOE_LENT_ONLY=1

# prompts: experts go to scratch memory on the card, and the card does not wait for the CPU. The recurrent layers work in parts of 512 tokens, so 4096 tokens fit in a batch
export TIGWELD_MID_BATCH="$UB" TIGWELD_MOE_SCRATCH_MIB="$SCRATCH" TIGWELD_MOE_SCRATCH_AHEAD=8 TIGWELD_MOE_SCRATCH_FIRST=1 TIGWELD_POOL_MIN_SLOTS=10
export TIGWELD_NEMO_PART=512 TIGWELD_NO_MEMORY=60 TIGWELD_INPUT_PATHS=1 TIGWELD_MOE_SCRATCH_BEGIN=0.67
# the weights of the large matrices are unpacked once for each batch, and the attention has kernels of its own
export TIGWELD_PP=3592

# answers: idle card memory holds experts. 300 MiB stay free for the desktop, and all of it goes back after 30 s without a request
export TIGWELD_MOE_CACHE_ELASTIC=3 TIGWELD_MOE_CACHE_REST=1 TIGWELD_LEND_ALL=1 TIGWELD_ONE_RANGE=1 TIGWELD_SMALL_POOL=1 TIGWELD_MOE_SWAP=1,1.3,1.0,8
export TIGWELD_SPARE_MIB=3000 TIGWELD_SPARE_KEEP_MIB=300 TIGWELD_SPARE_IDLE_S=30
# behind a prompt the card keeps the experts of the last answer
export TIGWELD_MOE_PROMPT_USES=16 TIGWELD_MOE_FILL=0 TIGWELD_MOE_SWAP_AFTER=0

if [ -e "$DRAFT" ]; then
  # drafts of up to 2 tokens. The numbers are ms per step with 1 to 3 tokens on this PC
  model=(-m "$DRAFT" --shard "$MODEL" --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic)
  args+=(-ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 1024)
  export TIGWELD_SPEC_MERGE=1 TIGWELD_SPEC_TRIM=1 TIGWELD_SPEC_LAZY_CLONE=1 TIGWELD_BLOCK_VERIFY=1
  export TIGWELD_SPEC_ADAPTIVE=1 TIGWELD_SPEC_ADAPTIVE_CURVE=15.8,21.2,27.4
fi

if [ -e "$LIST" ]; then
  export TIGWELD_DRAFT_VOCAB="$LIST"
  if [ -e "$DIRS" ]; then
    # the output matrix stays in RAM, the card has a rough copy
    export TIGWELD_SPLIT_HEAD="$DIRS"
    args+=(-ot '^output\.weight$=CPU')
  fi
fi
if [ -e "$ROUTER" ]; then
  export TIGWELD_MTP_WEIGHTS="$ROUTER"
fi

# kernels
export TIGWELD_MMVQ_WIDE=2 TIGWELD_MMVQ_FEW=1 TIGWELD_MMVF_FEW=1 TIGWELD_FEW_COLS=8 TIGWELD_Q8_SHARE=1
export TIGWELD_MOE_RELU=3 TIGWELD_NEMO_FUSE=111 TIGWELD_ROUTER_HOST=1 TIGWELD_ROUTER_FLAG=1 TIGWELD_MMVQ_FLOW=1 TIGWELD_INDEXER_LISTS=2 TIGWELD_INDEXER_INT8=1

# launches, copies and sampling
export TIGWELD_ONE_LAUNCH=1 TIGWELD_LATE_SYNC=1 TIGWELD_LATE_FILL=1 TIGWELD_KERNEL_COPY=65536 TIGWELD_COPY_MERGE=1 TIGWELD_GRAPH_ARENAS=8
export TIGWELD_KV_PAD=2048 TIGWELD_TOKEN_CACHE=1 TIGWELD_DEVICE_MIN_P=0.005 TIGWELD_PIN_STATE=1 TIGWELD_PIN_FREE=1
export MALLOC_ARENA_MAX=4 # of glibc: less RAM is lost in the heaps of the threads

# a new chat takes the common start of a saved one, a chat that its client has just shortened is not saved again
export TIGWELD_CKPT_SYSTEM=4096 TIGWELD_CKPT_FAR=8192 TIGWELD_SKIP_COMPACTED=1 TIGWELD_KEEP_SPLITS=1
if [ -n "${CHATS:-}" ]; then
  mkdir -p -m 700 "$CHATS"
  args+=(--cache-disk "$CHATS" --cache-disk-max-size "${CACHE_DISK_MB:-20480}")
fi
# a request with max_tokens from 1 to 8192, without tools and without the cache key of a chat is background work: it gives way to a chat, then it goes on. BACKGROUND=0: off
export TIGWELD_BACKGROUND="${BACKGROUND:-1-8192}"

# images: the weights of the encoder stay on the SSD, it uses card memory only while it reads an image
if [ "${IMAGES:-1}" = 1 ] && [ -e "$MMPROJ" ]; then
  export TIGWELD_MMPROJ_HOST=2
  args+=(--mmproj "$MMPROJ")
fi
if [ -n "${TEMPLATE:-}" ]; then
  args+=(--chat-template-file "$TEMPLATE")
fi

# nothp.py: no transparent huge pages for the whole process, as in our measurements. The RAM part of the experts turns them off by itself
exec python3 -I "$HERE/nothp.py" "$BIN/llama-server" "${model[@]}" "${args[@]}" \
  --fit off -ngl 99 -cmoe -c "$CTX" -np 1 -fa on -t 12 -ub "$UB" -b "$UB" -ctk q8_0 -ctv q8_0 \
  --moe-cache-mib 400 --moe-cache-cpu-share 1.0 -ctxcp 5 --checkpoint-min-step 0 -cram "${CACHE_RAM_MB:-1024}" \
  --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
