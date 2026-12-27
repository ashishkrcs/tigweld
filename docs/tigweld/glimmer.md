# Muse Glimmer 1.5 30B

A dense model with 52 layers and 400K tokens of context on a card with 8 GB. The weights alone take 11 GB, so the card and the CPU compute the feed-forward part of each layer at the same time.

| | |
|---|---|
| model file | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`, 10.99 GB. Most weights have 1.6 to 3.4 bits, the word table (2.7 GB of the file) has 16 |
| draft model | `DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf`, 0.90 GB |
| context | 400,128 tokens, K/V in Q4_0 |
| memory | 6.8 to 6.9 GiB on the card. In RAM: 4.2 GiB of pinned weights (feed-forward part and output matrix), 4.5 GiB of weights packed for the CPU, the word table of 2.5 GiB, and up to 4 GiB of saved chats |
| start script | [run-glimmer.sh](../../scripts/tigweld/run-glimmer.sh). The speeds below are with its two [side files](../../scripts/tigweld/README.md#side-files), which are not in this repository. Without them the model runs slower |

## Speed

December 27, 2026, RAM at 3600, context 400,128, the start script with its side files. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question about them, and the model writes 512 tokens. Nothing comes from a cache. Every single run, the first one with 4,274 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,274 | 521, 553, 552 | 49.4, 42.6, 38.3 | 66.3, 63.5, 65.4 |
| 32,946 | 525, 516, 506 | 35.5, 39.6, 38.2 | 67.3, 68.6, 69.6 |
| 131,250 | 426 | 30.6 | 80.3 |

llama.cpp f81a5a7, the base of this fork, on the same PC on the same day, with its default settings and a shorter context (`-c 40000`), and with the draft model of our start script (`-ctk q8_0 -ctv q8_0 --spec-type draft-dflash2 --spec-draft-n-max 7`). What does not fit on the card is computed by the CPU. llama.cpp does not count the memory of this draft model when it fits the layers to the card, so 2,048 MiB were kept free for it (`-fitt 2048`), which leaves fewer layers on the card:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,274 | 288, 309 | 2.1, 2.1 | 478.2, 473.8 |
| 4,274, with drafts | 269, 287, 285 | 3.7, 3.9, 3.1 | 722.9, 738.2, 732.8 |
| 32,946, with drafts | 313 | 3.5 | 755.7 |

Other texts, with an earlier build (60a305e85, December 26 and 27, 2026, RAM at 3600):

| | tok/s | ms per step |
|---|---|---|
| writes, new chat (2 runs of 4 answers, a single answer has 36 to 52 tok/s) | 46.2, 42.0 | 62.3, 62.2 |
| writes, chat of 11K tokens (2 runs of 2 answers, a single answer has 38 to 45 tok/s) | 44.8, 40.2 | 63.3, 63.9 |
| writes, answers to an agent in chats of up to 40K tokens | 48.8 | 74.1 |
| reads 10,863 tokens (2 runs) | 517, 535 | |
| reads the whole prompt of a new chat, 170 to 184 tokens | 400 to 446 | |
| reads a message of 111 tokens in a chat of 11K tokens (2 runs) | 328, 333 | |
| reads a chat of 374,175 tokens, mean over all of it (older build 3ebef7370) | 211 | |
| writes at the end of that chat (older build 3ebef7370) | 29.4, 28.0 | 124.2, 120.0 |

On average a step writes 2.2 to 3.7 tokens, because the draft model guesses ahead. That depends on the text, so ms per step is the better measure of the engine. In the first two rows the ms are weighted by how often each draft length comes up in use, in the other rows they are the plain mean.

## How it got there

The first run, with the build made for Qwen4, K/V in NVFP4 and 16K of context: 9.1 to 9.7 tok/s without drafts (the feed-forward part of the last 12 layers on the CPU), 5.7 to 7.2 tok/s with drafts (21 layers), and 106 tok/s for reading 9,763 tokens. Most of the slow reading came from NVFP4: with Q4_0 and nothing else changed it was 325 in place of 113 tok/s.

ms per step with 4 drafts, if nothing else is named. The first two rows were measured with 16K tokens of context and K/V in Q8_0, the others with 400K and Q4_0. They come from different tests, so a row does not always start where the one before ends. A cell is the place of one token in the chat memory (K/V).

| change | before | after |
|---|---|---|
| Kernels for 1 to 3 bit matrices with a few tokens at once (5 in this test), on the card and on the CPU | 341 to 346 | 172 to 174 |
| Each feed-forward matrix is split by neurons, both parts run at the same time. Faster kernels for Q2_K and Q3_K are in this number too | 172 to 174 | 108 to 110 |
| Chat memory that no chat uses yet holds weights until the chat needs it (400K context, short chats, the gain gets smaller as the chat grows) | 147 to 149 | 101 to 103 |
| While the CPU waits for the card, one thread per L3 cache reads the first weights of the next layer | 104 to 108 | 94 to 100 |
| Weights go over PCIe while the CPU computes, a simulated step plans who does what | 89 to 94 | 80 to 81 |
| Split output matrix: the card screens all 202,048 words, the exact rows of the few that count come from RAM. In the same test the drafts got a word list of up to 16,384 words | 82 to 83 | 73 to 74 |
| Drafts of up to 7 tokens, as long as the next one is worth its time, and a split of the matrices that is planned for such steps (2 runs of 6 prompts each, about half of the gain comes from one prompt) | 41.3, 42.6 tok/s | 45.6, 45.6 tok/s |
| New attention kernel for 4-bit K/V: a faster way to load K and V (half of the gain), and K times Q in INT8. One layer, the kernel alone, 512 tokens at 41K / 131K / 393K cells | 16.2 / 52.0 / 158.0 ms | 10.5 / 34.0 / 103.5 ms |
| Faster matrix kernels for prompts, this attention, checkpoints that no longer cut a batch in two, smaller changes: reading 10,863 tokens in pieces of 512 | 354 tok/s | 517, 535 tok/s |

With so many weights outside of the card, drafts first made the model slower: each extra token in a step was expensive, and the draft model took card memory from the layers. Only the kernels for a few tokens at once and the split turned this around.

More in [How it works](how-it-works.md).

## How exact it is

- FP32 sums in the attention. In a test with made-up data and batches of 512 tokens, the FP16 sums of before gave 72% of the right value when the attention was spread evenly over 131,072 cells, and 27% over 393,216 cells. While writing (1 to 8 tokens) the old sums were right too. We have no test that compares real answers of long chats. With the old sums the model still found a hidden code in a chat of 374K tokens, in 2 of 2 answers.
- K times Q in INT8: in a test of the whole attention on the card with made-up data, the error was the same as with FP16 (0.0002 to 0.0003). 13 of the 439 tests for attention with Q4_0 in `test-backend-ops` are above their limit (error 0.0009 to 0.036, limit 0.0005). In all 13, K is 0 and large values of V cancel out over many cells, so the error is in the sums and not in the INT8 product.
- The new tensor core kernel for IQ1_M has twice the error of the old one, the ones for IQ2_S and IQ2_XS 8 to 11% more.
- The split output matrix can leave out words that are more than 10 logits below the best one (less than 1/22,000 of its probability). Its safety distance for the error of the rough copy is 3 standard deviations (Nano 4, Qwen4 6), so about 1 in 740 words that stand right at this limit are missed.
- The largest rounding is not in the kernels: K/V has 4 bits, and most weights have 1.6 to 3.4 bits. We did not measure what that costs with this model, and there was no large benchmark of its quality.

## What did not work

- 100 tok/s was the goal and is not reached. PCIe is the limit in steps with up to 3 drafts, the CPU and the RAM in longer ones.
- Huge pages for the CPU weights (under 1%), threads fixed to cores (no gain in the model, 6 to 9% slower in a loop of the CPU kernels), core scheduling (25% slower in the same loop), 11 threads in place of 12 (the same speed in an early test).
- Compressing the weights without loss: a sample of about 46 MiB of the file could shrink by only 3.6 to 5.5%.
- Draft trees (on paper -3 to +7%, the middle is +1%) and more than 7 drafts. In an older build the same test gave 35.9 tok/s with up to 7 drafts and 30.2 tok/s with up to 10: a step with 7 drafts took 102 ms, one with 8 took 125 ms and one with 10 took 196 ms.
