# NemoChonk-Nano 95B A7B

Also called Mistral 5 Nano, on these pages just Nano. A mixture of experts with 40 blocks. 28 of them have 512 experts each, and a token uses 10 of the 512. 32 blocks are recurrent, 8 have an attention that reads 2,048 picked positions, and a small draft layer guesses the next tokens. Its file does not fit in the RAM of the PC.

| | |
|---|---|
| model file | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf`, 34.1 GB, 29.9 GB of it are the 14,336 experts |
| draft layer | a [side file](../../scripts/tigweld/README.md#side-files) of 1.1 GB that we made, with its experts in IQ2_S |
| context | 409,600 tokens, K/V in Q8_0 |
| memory | 6.6 to 6.9 GiB on the card, up to 21.5 GiB of RAM for experts, the rest is read from the SSD |
| start script | [run-nano.sh](../../scripts/tigweld/run-nano.sh) |

All numbers are from an uncensored copy of this file. Its experts are the same, byte for byte, and the whole file is 0.2 GB larger.

## Speed

December 27, 2026, RAM at 3600, context 409,600, the start script with its [side files](../../scripts/tigweld/README.md#side-files), which are not in this repository. [bench.py](../../scripts/tigweld/bench.py) sends source files of this repository and a question about them, and the model writes 512 tokens. Nothing comes from a cache. Every single run, the first one with 4,137 tokens is the first request after the start:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,137 | 868, 1,387, 1,421 | 67.4, 78.9, 77.8 | 22.5, 20.7, 19.8 |
| 32,809 | 1,597, 1,535, 1,543 | 75.6, 72.9, 81.4 | 21.7, 21.8, 22.2 |
| 131,113 | 1,507, 1,453, 1,442 | 63.4, 71.2, 64.7 | 24.6, 25.6, 25.6 |

A step makes up to 2 drafts, checks them in one pass of the model and writes 1 to 3 tokens. How many depends on the text, so the ms per step are the better measure of the engine.

llama.cpp f81a5a7, the base of this fork, on the same PC in the same hour, with its own options for a model like this (`-c 40000 -ctk q8_0 -ctv q8_0 --moe-cache-fit`), and the same with the draft layer of our start script (`--spec-type draft-mtp --spec-draft-n-max 2`). The experts do not fit in the RAM. llama.cpp maps the file, so the system reads the missing ones from the SSD whenever they are needed, in a step as well:

| tokens in the prompt | reads, tok/s | writes, tok/s | ms per step |
|---|---|---|---|
| 4,137 | 68, 144 | 15.8, 11.1 | 63.2, 90.0 |
| 32,809 | 184 | 12.8 | 78.4 |
| 4,137, with drafts | 71, 81 | 9.8, 5.2 | 173.3, 416.4 |
| 32,809, with drafts | 78 | 10.3 | 198.1 |

Other texts, with an earlier build of the same day (7766b5688). One run each, the long table two and with 20.0 GiB of RAM for experts:

| prompt | tokens | reads | writes |
|---|---|---|---|
| a question about 72,000 characters of documentation, first prompt after a start | 20,381 | 1,200 tok/s | 80.9 tok/s |
| long table with ten questions | 36,100 | 1,518 and 1,603 tok/s | 99.7 and 98.9 tok/s |
| long text, then turns in the same chat, two of them with a picture | 292,414 | 1,361 tok/s | 48.5 to 69.1 tok/s |
| a question in a new chat, right after the long one | 152 | 109 tok/s | 46.2 tok/s |
| short questions: facts, code, math, while another program held 160 MiB of the card | 25 to 57 | | 69.0, 84.2, 88.1 tok/s |

Writing by the length of the chat, mean over about 200 answers to an agent, with two older builds of the same day:

| tokens in the chat | under 50K | 50K to 100K | 100K to 200K | 200K to 300K | 300K to 400K |
|---|---|---|---|---|---|
| writes, tok/s | 81 | 78 | 72 | 66 | 65 |

## How it got there

Writing in tok/s at 32K context and temperature 0, one run each, from three sessions. Nearly the same settings gave up to a quarter less in another session, so the step from one row to the next is not the gain of that change alone:

| what was new | short | facts | code | math | after 3,094 tokens |
|---|---|---|---|---|---|
| experts on card, in RAM and on the SSD, no drafts | 40.2 | 51.6 | 51.5 | 52.3 | 55.2 |
| min-p on the card, experts change places between card and RAM | 45.2 | 58.5 | 58.2 | 61.8 | 59.5 |
| up to 2 drafts | 50.3 | 70.0 | 74.4 | 82.5 | 61.1 |
| unused memory lent to experts | 54.2 | 68.4 | 82.1 | 84.2 | 68.9 |
| K/V in 8 bits | 53.2 | 68.6 | 85.6 | 84.7 | 72.3 |
| the same as the row above, measured again in the next test | 54.5 | 74.6 | 75.0 | 80.5 | 68.2 |
| use counts with two half-lives | 51.9 | 75.3 | 80.2 | 85.6 | 77.3 |

Reading at 409,600 context. Before: batches of 1,024 tokens. After: batches of 4,096 tokens and other changes of December 27. Only the first and the last row have the new search kernels:

| tokens | before | after |
|---|---|---|
| 36,100 | 986 tok/s | 1,518 and 1,603 tok/s |
| 61,729 | 791 tok/s | 1,267 tok/s |
| 99,895 | 1,048 tok/s | 1,546 tok/s |
| 285,968 | 902 tok/s | 1,399 and 1,445 tok/s |

What is behind it, more in [How it works](how-it-works.md):

- **Experts in three places.** While the model writes in a chat of 292,000 tokens, 45 to 49% of the expert uses are on the card, nearly all others in RAM, and 0.6 to 2.5% come late from the SSD.
- **The CPU starts early.** The router of this model reads its input from before the mixer of the block, so the CPU computes its experts while the card still runs the attention or the recurrent layer.
- **Zeros are skipped.** 84% of the hidden units of an expert are exactly zero for a given token.
- **Prompts in two passes.** The card computes the experts that it has, while others arrive in a scratch area. A second pass adds them. The CPU takes the rest: about half of the experts, but only 6 to 8% of the uses, because each of them is needed by only a few tokens of the batch.
- **Lists in place of masks** for the attention: 21.4 -> 3.7 ms for search and attention of one block with 256 tokens and 131,072 keys (a test of the kernels alone, with made-up data).
- **Batches of 4,096 tokens** in a compute buffer of 584 MiB.
- **The output matrix is split**: 161.7 MiB on the card in place of 408.0.

## Images

The image encoder (1.8 GB) stays on the SSD. Its layers go to the card one by one while an image is encoded, and its compute buffer uses the scratch area of the experts.

| image | tokens | CPU, 12 threads | card, only the encoder runs |
|---|---|---|---|
| 640 x 480 | 431 | 13.1 s | 1.4 s |
| 1280 x 720 | 1,221 | 47.2 s | 1.8 to 1.9 s |
| 1540 x 1540 | 2,161 | 121 s in full precision | 3.9 s |

In the running server (December 27, 2026) 640 x 480 took 0.4 to 0.6 s, 1280 x 720 1.8 to 1.9 s and 1920 x 1080 2.9 to 3.0 s. The first three images after the start took 3.4 to 3.9 s each. In this test all 26 answers were right: 22 about numbers, colors and small text in images, two about chats with an image in them, and two others. The lowest free memory of the card was 245 MiB meanwhile.

## Limits

- When another program needs RAM, the store of experts gets smaller and the model slower. In a test with an earlier build a program took 3 GiB in 5 seconds: all requests were answered, and 1,445 MiB was the least that stayed free.
- In mixed use (chats, titles, pictures) the SSD counts more than in one long chat: about 5% of the experts that the CPU computes while it writes were not in RAM yet, and 13% while it reads.
- When another program takes the last memory of the card, the server can end with "out of memory".
- At temperature 0 the same prompt does not always give the same words, not even a short one. An expert can be on the card in one run and on the CPU in the next one, and the two round differently.
- In our small checks all hidden codes in texts of 118K to 314K tokens were found, and 9 of 10 values of a long table were right. There was no large benchmark of the quality.
- Others saw this model repeat its own turns in chats of about 300,000 tokens and more, also with the original weights and other engines.
