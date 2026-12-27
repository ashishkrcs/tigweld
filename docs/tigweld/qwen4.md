# Qwen4 35B A3B

A mixture of experts with 40 layers. Each layer has 256 experts, and a token uses 8 of them. 30 layers are recurrent, 10 have a sparse attention. A table of 41 GB gives extra rows for groups of words, and a small draft layer guesses the next tokens.

| | |
|---|---|
| model file | `Qwen4-35B-A3B-GSQ-RCO-Q3_K`, 16.6 GB, the experts mostly in Q3_K and Q2_K |
| word table | `Qwen4-35B-A3B-ngram-BF16.gguf`, 41 GB, stays on the SSD |
| context | 1,048,576 tokens, K/V in NVFP4 |
| start script | [run-qwen4.sh](../../scripts/tigweld/run-qwen4.sh) |

The numbers since December 24 are from an uncensored copy of this file. 78 of its 911 tensors have other values, the size and all types are the same.

## Speed

December 27, 2026, RAM at 3600, context 1,048,576, the start script with its three [side files](../../scripts/tigweld/README.md#side-files), which are not in this repository. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question about them, and the model writes 512 tokens. Nothing comes from a cache. Every single run, the first one with 4,148 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,148 | 1,263, 2,209, 2,252 | 134.3, 181.0, 160.1 | 17.0, 15.3, 14.0 |
| 32,820 | 2,591, 2,592, 2,574 | 182.5, 182.2, 188.2 | 16.4, 15.6, 15.6 |
| 131,126 | 2,447, 2,428, 2,444 | 178.3, 162.0, 196.1 | 16.8, 16.3, 17.1 |

A step makes some drafts, checks them in one pass of the model and writes one or more tokens. How many depends on the text, so the ms per step are the better measure of the engine.

llama.cpp f81a5a7, the base of this fork, on the same PC in the same hour, with its own options for a model like this (`-c 140000 -ctk q8_0 -ctv q8_0 --moe-cache-fit --spec-type draft-mtp --spec-draft-n-max 3`). The shorter context leaves it more of the card for experts:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,148 | 626, 654, 648 | 27.8, 34.7, 27.4 | 80.9, 79.2, 80.3 |
| 32,820 | 652, 646, 638 | 32.2, 33.7, 29.4 | 82.5, 83.3, 85.7 |
| 131,126 | 595 | 29.3 | 85.1 |

With its default settings (only `-c 140000`, no drafts) it read 384 to 418 tok/s and wrote 30.2 to 31.6 tok/s, at 31.7 to 33.1 ms per step (five runs with 4,148 and 32,820 tokens).

In use, an earlier build of this fork (d35d96cd2, December 24, 2026) wrote 196.4 and 195.6 tok/s, at 15.1 ms per step. This is from two replays of a part of a coding session: 13 requests in chats of 34K to 100K tokens, with the same answers each time. With the reading of the new tokens in between, about 880 per request, it is 187 to 188 tok/s. The first prompt of 29K tokens is not counted.

At greater length (development builds of the same day, RAM at 2133, one public text, answers of 800 to 3,000 tokens, one or two runs per number, five for writing at 1M):

| tokens in the chat | reads | writes |
|---|---|---|
| 128K | 2,190 tok/s for the first 128K | 164 tok/s, 17.9 ms per step |
| 512K | 1,912 tok/s from 128K to 512K | 170 tok/s, 22.6 ms per step, the drafts fit this text better (3.9 tokens per step, at 128K 2.9) |
| 1M | 1,604 tok/s for the second half | 130 to 134 tok/s, 21.1 to 22.5 ms per step |

A full read of 1M tokens takes about 10 minutes.

## How it got there

The first table is from the original file (December 21 to 23). Fixed prompts with the RAM at 2133 MT/s, three runs or more per number. Only the two numbers at 120K in the first row are from an earlier test next to other programs (one run for reading, two for writing).

| build | what is new | reads 32K / 120K, tok/s | writes at 4K / 32K / 120K, tok/s |
|---|---|---|---|
| llama.cpp f81a5a7 | plain settings, 3 drafts | 337 / 333 | 31.9 / 29.4 / 25.0 |
| 36a3935cd | settings of llama.cpp (batches of 2,048, K/V in Q8_0, its expert cache), and idle card memory holds experts | 1,013 / 903 | 65.7 / 59.0 / 53.2 |
| 55a7aa3f3 | shorter steps, prompts stream the experts | 1,480 / 1,264 | 105.6 / 103.0 / 77.6 |
| 4b62ad8f2 | kernels for small and large batches, longer drafts | 2,375 / 2,219 | 145.0 / 126.1 / 99.1 |

The texts were not the same in all rows, so the steps between them are not exact: with the texts of the last row, 55a7aa3f3 read 1,472 / 1,314 and wrote 112.0 / 106.7 / 85.8 tok/s. A third of the runs at 4K in the last row are short chats.

The next build, d35d96cd2, wrote 171.6 tok/s in the replay in which 4b62ad8f2 wrote 125.9. The same test with the RAM at 3600 in place of 2133 gave 191.9, so the RAM alone made it 12% faster (one run each). The 196 above are from later runs with the start script.

Some of the changes from 4b62ad8f2 to d35d96cd2, measured one at a time, in ms per step (RAM at 2133, chats of 30K tokens where no length is given):

| change | gain |
|---|---|
| K/V in RAM, a block store on the card | 1.21 at 79K tokens, 1.50 at 110K |
| split output matrix | 0.91 at 8K, 1.66 at 110K |
| one operation picks the blocks of the attention | 0 at 8K, 0.77 at 79K, 1.07 at 110K |
| shared expert as one kernel | 0.45 |
| few launches per step, the card waits for the CPU | 0.41 |
| K/V in NVFP4 | 0.35 |
| kernel for experts with 64 values per thread | 0.27 |
| server queue without needless wake-ups | 0.25 to 0.30 |

[How it works](how-it-works.md) has the ideas behind them.

## Quality

The weights are not changed by any of this. The numbers are rounded in another way, because experts are computed on the card or on the CPU, some new kernels add in another order, and the K/V are in 4 bits.

All three columns ran the same file, the uncensored copy, on December 24:

| check | llama.cpp f81a5a7, K/V in FP16 | 4b62ad8f2, K/V in Q8_0 | d35d96cd2, K/V in NVFP4 |
|---|---|---|---|
| hidden facts at 128K tokens | 121 of 129 | 121 of 129 | 121 of 129 (a build shortly before it) |
| loss of the first token after a prompt, mean of 400 prompts (the differences have an error of 0.005) | 0.4830 | 0.4773 | 0.4860 |
| same best token as llama.cpp there | | 98.5% | 97.8% |

- Perplexity with NVFP4 in place of Q8_0: 1.0012 +- 0.0023 times as large, and no loss that grows with depth up to 256K tokens.
- Another text with hidden facts, K/V in NVFP4: 26 of 26 found at 128K tokens, 101 of 104 at 512K, 195 of 209 at 1M (development builds of December 24).
- 4b62ad8f2, one run each: HumanEval 151 of 164, 40 of 40 bug fixes with tools, 36 of 40 math problems. The uncensored copy: 153 of 164, 40 of 40, 36 of 40.
- At temperature 0 the same prompt does not always give the same words. An expert can be on the card in one run and on the CPU in the next one, and the two round differently.

## Images

With the smaller image file that [make_mmproj_small.py](../../scripts/tigweld/make_mmproj_small.py) makes. Its weights stay in the file and go to the card layer by layer while an image is encoded. In the running server (December 27, 2026):

| image | tokens | encoding |
|---|---|---|
| 640 x 480 | about 310 | 0.3 s, the first one after the start 1.0 s |
| 1280 x 720 | about 890 | 0.9 to 1.0 s |
| 1920 x 1080 | about 2,050 | 2.3 s |

In this test all 26 answers were right: 22 about numbers, colors and small text in images, two about chats with an image in them, and two others. The lowest free memory of the card was 275 MiB meanwhile.

## Memory with 1M of context

| card | MiB |
|---|---|
| dense weights | 1,985 |
| compute buffer, lent to experts while the model writes | 1,088 |
| work area for the K/V of a prompt, also lent | 576 |
| index of the attention and its 4-bit copy | 586 |
| split output matrix | 155 |
| K/V: the blocks that were used last and the last 1,024 tokens, and the recurrent state | 180 |
| rows of the large model for the draft layer | 128 |
| experts | 865, and up to 3,000 more when they are free. 300 stay free for the desktop |

RAM: 12.6 GiB of locked weights (12.2 GiB of experts, the rest is the exact output matrix), and up to 6.2 GiB of K/V when the chat has 1M tokens.

## Limits

- The start script saves no chats on the SSD, so after a restart a chat is read again: about a minute for 128K tokens, about 10 minutes for 1M. With `--cache-disk` the server saves chats, but not one of more than 17K tokens that waits in RAM while another one runs.
- If the CPU is late by more than about a second, the request ends with "Compute error." and the next one goes on from the last checkpoint.
- A chat that does not fit in the free RAM gets an error.
