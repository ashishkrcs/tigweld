# Muse Glimmer 1.5 30B

A dense model with 52 layers, 1M tokens of context and pictures on a card with 8 GB. The weights alone take 11 GB, so the card and the CPU compute the feed-forward part of each layer at the same time.

| | |
|---|---|
| model file | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf`, 10.99 GB. Most weights have 1.6 to 3.4 bits, the word table (2.7 GB of the file) has 16 |
| draft model | `DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf`, 0.90 GB |
| image encoder | `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.06 GB. It stays on the SSD, the card gets it part by part while it reads a picture |
| context | 1,048,576 tokens, or 400,128 with 4 GB less RAM (`CTX=400128`). The start script takes 400,128 by itself without its side files, or if less than 6,884 MiB of the card are free. K/V in Q4_0, in the 39 layers with a window of 2,048 tokens in Q8_0 |
| memory | 6.9 GiB on the card, and 168 MiB more that the desktop can take back at any time. In RAM: 13.0 GiB in a chat of 24,825 tokens and 16.5 GiB in one of 995,553, and up to 4 GiB of saved chats |
| start script | [run-glimmer.sh](../../scripts/tigweld/run-glimmer.sh). The speeds below are with its two [side files](../../scripts/tigweld/README.md#side-files), which are not in this repository. Without them the model runs slower, and 1M tokens do not fit |

## Speed

December 29, 2026, RAM at 3600, the start script with its side files and 1M tokens of context. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question about them, and the model writes 512 tokens. Nothing comes from a cache. Every single run, the first one with 4,274 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,274 | 800, 862, 865 | 63.8, 59.4, 54.5 | 47.6, 45.3, 45.3 |
| 32,945 | 845, 850, 796 | 51.4, 56.4, 66.9 | 47.3, 48.4, 53.0 |
| 131,250 | 690 | 43.0 | 57.2 |

On average a step writes 2.2 to 4 tokens, because the draft model guesses ahead. That depends on the text, so ms per step is the better measure of the engine.

Longer chats, the same day and the same settings. The chats are made of source files and manual pages and were saved before. Each answer has 300 tokens, the ms are the mean over the lengths of the drafts in daily use, and the reading speed is for about 4,400 new tokens at the end of the chat:

| tokens in the chat | reads, tok/s | ms per step |
|---|---|---|
| 24,825 | 748 | 48.6 |
| 76,581 | 662 | 52.8 |
| 382,905 | 367 | 80.7 |
| 995,553 | 205 | 147.4 |

A step takes longer in a longer chat for two reasons: 13 of the 52 layers look at the whole chat, and the chat takes card memory from the weights (52 MiB for each 14,563 tokens).

llama.cpp f81a5a7, the base of this fork, on the same PC on December 29, 2026, with a shorter context (`-c 40000`), one run each. The feed-forward part of the first N layers stays in RAM (`-ncffn N`, the smallest N that works, `-lm none`), all other parts are on the card. While it writes, the CPU computes the parts that are in RAM. With `GGML_OP_OFFLOAD_MIN_BATCH=1` the card computes them too, and their weights cross PCIe in each step:

| settings | tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|---|
| `-ub 4096 -b 4096 -ncffn 29`, K/V in Q4_0, no drafts | 32,945 | 397 | 2.2 | 463 |
| `-ub 2048 -b 2048 -ncffn 23`, K/V in Q8_0, no drafts | 32,945 | 396 | 2.3 | 426 |
| `-ub 512 -ncffn 16`, K/V in Q8_0, no drafts | 32,945 | 361 | 3.3 | 301 |
| `GGML_OP_OFFLOAD_MIN_BATCH=1 -ncffn 27`, K/V in Q4_0, 7 drafts | 32,945 | 340 | 5.9 | 445 |
| the same with 3 drafts | 32,945 | 340 | 6.0 | 364 |
| the same with 7 drafts | 4,274 | 335 | 8.2 | 440 |
| the same with 3 drafts | 4,274 | 336 | 8.2 | 361 |
| the same with `-ncffn 15`, no drafts | 4,274 | 375 | 5.0 | 201 |

With its default settings, which put whole layers on the CPU, and with 7 drafts it read 313 and wrote 3.5 tok/s with 32,946 tokens in the prompt (December 27).

## How it got there

The first run, with the build made for Qwen4, K/V in NVFP4 and 16K of context: 9.1 to 9.7 tok/s without drafts (the feed-forward part of the last 12 layers on the CPU), 5.7 to 7.2 tok/s with drafts (21 layers), and 106 tok/s for reading 9,763 tokens. Most of the slow reading came from NVFP4: with Q4_0 and nothing else changed it was 325 in place of 113 tok/s.

ms per step, if nothing else is named. They come from different tests, so a row does not always start where the one before ends. The first rows are steps with 4 drafts, the first two of them with 16K tokens of context and K/V in Q8_0. The rows from the tiles on are means over the lengths of the drafts in daily use, in chats of 24K / 75K tokens. A cell is the place of one token in the chat memory (K/V).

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
| The same bits in another order: tiles of 4 rows and 512 values. One kernel on each side of the CPU part, denser rows for the CPU, a plan with the new times | 64.5 / 70.3 | 54.9 / 59.0 |
| 168 MiB more of the card, in memory that the driver takes back when the desktop needs it, and a part of the draft model on the CPU | 54.9 / 59.0 | 52.4 / 56.1 |
| A kernel for the tiles with 512 columns: reading 9,231 tokens | 502 tok/s | 800 tok/s |
| 1M in place of 400K tokens of context: all free card memory is one connected area, with a plan for each size of the chat. A chat of 382,905 tokens with a limit of 1M | 93.1 | 84.0 |
| A second attention kernel for long chats. One layer, the kernel alone, 5 / 8 / 512 tokens at 196,608 cells | 0.63 / 0.81 / 51.6 ms | 0.42 / 0.51 / 29.5 ms |

With so many weights outside of the card, drafts first made the model slower: each extra token in a step was expensive, and the draft model took card memory from the layers. Only the kernels for a few tokens at once and the split turned this around.

On our PC the model file is a mix: 75 of the matrices (30 of the feed-forward part, 45 of the attention) come from the other files of the same maker, with fewer bits, and the K and V weights have 4 and 5 bits in place of 8. The model has the same measured quality as the file of the table with K/V in Q4_0 in all layers, because the chat memory of the layers with a window is finer (Q8_0). Both changes together: 49.9 / 54.3 -> 46.5 / 50.6 ms per step. The start script uses the file of the table as it is.

More in [How it works](how-it-works.md).

## How exact it is

- FP32 sums in the attention of prompts. In a test with made-up data and batches of 512 tokens, the FP16 sums of before gave 72% of the right value when the attention was spread evenly over 131,072 cells, and 27% over 393,216 cells. While writing (1 to 8 tokens) the old sums were right too.
- The second attention kernel, for more than 4,096 cells, adds in FP16 for 1,024 cells and then moves its sums. A simulation of it with real K, V and Q of the model has an error of 0.2% per layer in a chat of 1.06M tokens. The 4 bits of K alone cost 6.6% per layer, the ones of V 3.8%.
- K times Q in INT8: in a test of the whole attention on the card with made-up data, the error was the same as with FP16 (0.0002 to 0.0003). All 404 tests for attention with Q4_0 in `test-backend-ops` pass with the switches of the start script (limit 0.0005), also the 14 of them in which large values of V cancel out over many cells.
- Finding small facts in a very long chat: one chat of source files, grown to 1,040,000 tokens, with a line like "the locker number of Marlow is 14401" about every 16,000 tokens. At 250K, 500K, 750K, 1,000K and 1,040K tokens we asked for 12 of these numbers, picked at random from the whole chat: 12 of 12 were right each time. This was one run with the model file of our PC, and it tests finding, not understanding.
- The new tensor core kernel for IQ1_M has twice the error of the old one, the ones for IQ2_S and IQ2_XS 8 to 11% more.
- The split output matrix can leave out words that are more than 10 logits below the best one (less than 1/22,000 of its probability). Its safety distance for the error of the rough copy is 3 standard deviations (Nano 4, Qwen4 6), so about 1 in 740 words that stand right at this limit are missed.
- The largest rounding is not in the kernels: K/V has 4 bits, and most weights have 1.6 to 3.4 bits. We did not measure what that costs with this model, and there was no large benchmark of its quality.

## What did not work

- 100 tok/s was the goal and is not reached. Card, PCIe, CPU and RAM are all busy at the same time.
- Skipping weak parts of the chat: 90% of the attention of a typical head goes to about 4,100 of 81,000 cells, but which ones is only known after the search, and a block of cells that no head needs is rare.
- Huge pages for all memory: the system moves pages while the CPU needs the RAM. Only for memory that asks for them they save 1.2 ms per step.
- Threads fixed to cores (no gain in the model, 6 to 9% slower in a loop of the CPU kernels), core scheduling (25% slower in the same loop), 11 threads in place of 12 (the same speed in an early test).
- Compressing the weights without loss: a sample of about 46 MiB of the file could shrink by only 3.6 to 5.5%.
- Draft trees (on paper -3 to +7%, the middle is +1%) and more than 7 drafts. In an older build the same test gave 35.9 tok/s with up to 7 drafts and 30.2 tok/s with up to 10: a step with 7 drafts took 102 ms, one with 8 took 125 ms and one with 10 took 196 ms.
- 2 bits for the attention weights and 3 bits for K/V: the text gets worse.
