# Long conversations: up to 1,048,576 tokens (`CONTEXT=1M`)

Kimi K3.1 Pro reads up to 1,048,576 tokens (its `max_position_embeddings`). The profiles serve conversations of up to
262,144 tokens. `CONTEXT=1M` raises that to the model's own limit; the default stays 262,144.

Tags: [code] read in the source; [log] an engine's own start-up line; [calc] arithmetic on those; [meas] measured;
[est] an estimate, not yet measured.

## 1. The switch

`CONTEXT=1M` in `config.env` or the environment of `engine/k31.sh up`. It changes two things: the longest request
(`MAXLEN` 1,048,576) and where the drafter keeps its keys and values (host memory instead of GPU memory,
`K31_DRAFT_KV_HOST=1`, section 3). The model's own numbers do not change. What it costs: the GPU memory for one such
conversation (the profiles' 16 GiB of KV memory become 19, 21 with images: that much less stays free while serving),
23 GiB of host memory, pinned, and a little decode speed at every length (section 4).

`KV_FORMAT` names how the sparse attention's keys are kept: `fp8`, the default, as before; `fp8i4` keeps the index keys
in 4-bit MXFP4 (68 B a token and layer instead of 132: vLLM's `indexer_kv_dtype mxfp4`), the latent as `fp8`. With it a
GPU block holds 253,231,104 B and a 1M conversation needs 17 GiB of KV memory instead of 19. The engine's prologue
writes the MXFP4 key with vLLM's own code and vLLM makes the MXFP4 query; the selection of the 2,048 keys a token reads
can move a little where keys score nearly alike (texts of up to 2,048 tokens keep every key, so short answers do not
change), and the scores run at FP4's rate. `engine/tests/test_dsa_fp4_gpu.py` checks the written bytes against vLLM's
writers on a GB300.

## 2. Where the keys and values go

vLLM keeps the cache in blocks of 16,384 tokens; one block holds every layer's pages for those tokens [log]:

| part | per token | per block |
|---|---|---|
| sparse attention latent and its rope part, 24 layers (FP8) | 24 x 576 B | 24 x 9,437,184 B |
| index keys, 24 layers (FP8 and a 4-byte scale) | 24 x 132 B | 24 x 2,162,688 B |
| the drafter's keys and values, 5 layers (BF16) | 5 x 4,096 B | 5 x 67,108,864 B |
| together | 37,472 B | 613,941,248 B (614,135,808 with vLLM's alignment) |

The linear-attention layers keep 69 x 6,807,552 B of state a conversation (469.7 MB), in 3 blocks whatever its length.
16 GiB of KV memory are 27 blocks; a 262,144-token conversation takes 16 + 3. A conversation of 1,048,576 tokens would
take 64 + 3 and the block vLLM keeps back: 38.9 GiB. The drafter's part is 55% of every block, though its attention reads
only its last 2,048 tokens.

## 3. The drafter's keys and values in host memory (`K31_DRAFT_KV_HOST=1`)

`engine/k31_engine/draftkv.py`. The drafter's five layers keep the block table of the sparse attention's layers (the
same blocks and prefix-cache hits); only their pages leave the GPU block, for one region of pinned host memory with the
same block numbers, which the GPU reads and writes in place over the C2C link (as the embedding table is read). A GPU
block then holds 278,396,928 B (63,191 tokens a GiB instead of 28,655); the linear-attention states go into 2 groups, 6
of the smaller blocks a conversation. A 1M conversation needs 71 blocks with the one kept back: 19 GiB of KV memory
(21 with images, whose 2 GiB come out of it). The KV store in host memory (`KV_HOST_GB`) is sized after the drafter's
region and keeps each block's drafter pages beside its GPU pages, so a conversation it brings back drafts as before.
The drafter computes the same values and reads them back unchanged: its drafts, and every answer, are the same. Each
drafting pass reads its window, 42 MB for one conversation, over C2C instead of from GPU memory [est: 0.05-0.2 ms a
step]; prompts write 20 KB a token to host memory.

### 3.1 The drafter's keys and values in FP8 (`KV_DRAFT=fp8`)

A separate setting, off by default, with or without `CONTEXT=1M`. vLLM gives a GQA drafter beside this model's sparse
attention FlashAttention and BF16 keys and values unless the speculative config names a dtype; `KV_DRAFT=fp8` names `fp8`
there. The cache writes take a per-tensor scale of 1, and FlashAttention 4 on this GPU reads FP8 keys and values with an FP8
query, which vLLM's attention layer casts the same way.

The answers' distribution cannot change: the drafter only proposes tokens, and the model checks them with the drafter's
own probabilities. How many drafts are taken can (est. 0-4% fewer tokens a step). With the drafter's pages in the GPU
block a block shrinks from 613,941,248 B to 446,169,088 B; the linear-attention states then take 2 groups (6 of the smaller
blocks a conversation instead of 3 larger ones), so 16 GiB hold 38 blocks: 1.73 conversations of 262,144 tokens instead
of 1.42. With `K31_DRAFT_KV_HOST=1` the GPU block is unchanged and the drafter's host region and window reads halve.
`engine/tests/test_draft_fp8_gpu.py` checks FlashAttention 4 in the drafter's shape with FP8 against BF16 keys and values on
a GB300.

## 4. Speed at long context [est]

What grows with the context at decode is the index branch: it scores every earlier key in each of the 24 sparse layers
(132 B a key: 138 MB a layer at 1M) and selects the best 2,048; the sparse attention and the linear-attention layers do
not grow. At 1M that adds about 1-2 ms to a step: 82-95% of the short-context speed. A prompt's index branch is
quadratic: each token scores every earlier one; a 1M prompt reads at about 3,000-3,600 tokens a second on average, 5-6
minutes.

## 5. Checks

`engine/tests/test_draftkv_cpu.py` runs vLLM's own planning and allocation code on the CPU: vLLM's start-up numbers are
reproduced (20 GiB: 34 blocks, "469,099 tokens, 1.79x" at 262,144), then the patched layout (77 blocks in 20 GiB, 61 in
16), the drafter's views in the host region and the KV store's two regions.
`engine/tests/test_k31sh_context.sh`: `k31.sh`'s commands with `CONTEXT` and `KV_FORMAT` (unset: byte for byte as before).
A measuring run (one station) checks needles at 10, 50 and 90% of prompts of 256K, 512K and 1M tokens, the decode speed
at those lengths, the GPU memory while the 1M prompt is read, and rot32 and the long prompts' closeness against 1.9's.

## 6. Measured (12-12)

Measured on 12-12 with this code (b8126fe) on one DGX Station whose record store sat on its RAID1 root drive, profile
`default`, one start for each column [meas]; a needle test through the server (codes at 10, 50 and 90% of each prompt,
then an answer of 1,024 tokens), lil-bench's decode cells at short context, and the KLD harness run as derpk31duo runs
it. Steps a second are the engine's; tokens a second follow from them and how many of the drafter's guesses a step
takes, which depends on the text (2.54 a step for the short conversations; 2.47-2.63 for the needle tests' answers).

| | `CONTEXT` unset | `CONTEXT=1M` | `CONTEXT=1M KV_FORMAT=fp8i4` | `KV_DRAFT=fp8` |
|---|---|---|---|---|
| start | 802 s | 802 s | 842 s | 842 s |
| vLLM's KV cache | 372,520 tokens (1.42x at 262,144) | 1,093,514 (1.04x at 1,048,576) | 1,078,535 (1.03x) | 452,794 (1.73x at 262,144) |
| GPU memory used when ready | 243,809 MiB | 248,271 MiB | 245,267 MiB | 244,171 MiB |
| host memory | KV store 43.5 GiB | the drafter's 22.8 GiB (pinned in 0.9 s), KV store 32.4 GiB | 22.5 GiB, KV store 28.6 GiB | KV store 43.6 GiB |
| steps a second, 1 / 2 / 4 conversations | 30.3 / 40.9 / 49.9 (two runs) | 30.1 / 41.0 / 49.4 | 31.1 / 42.2 / 48.6 | 30.5 / 41.9 / 50.0 |
| codes found at 10/50/90% | 256K: 3 of 3 | 256K, 512K, 1M: 3 of 3 each | 256K, 1M: 3 of 3 each | 256K: 3 of 3 |
| first token: 256K / 512K / 1M | 61.0 s | 61.0 / 138.4 / 365.5 s | 60.4 / - / 334.7 s | 61.1 s |
| decode steps a second: 256K / 512K / 1M | 28.1 | 27.8 / 28.7 / 27.7 | 28.4 / - / 25.8 | 27.9 |
| least free GPU memory while the 1M prompt was read | | 2,345 MiB | | |

KLD: with `CONTEXT=1M` 0.0411 on fixed text (top-1 94.46%) and 0.0468 on the long prompts (0.0347 on the decoded rows,
0.0616 on the generated rows inside the prompts); with `KV_FORMAT=fp8i4` as well 0.0427 and 0.0472 (0.0356 / 0.0614).
1.9 in the same harness: 0.0418 and 0.0465.

Against section 4's estimates: the decode at 1M ran at 92% of a short conversation's steps a second (estimated 82-95%),
and the 1M prompt read at 2,832 tokens a second, 6.1 minutes (estimated 3,000-3,600 a second, 5-6 minutes). With
`fp8i4` the 1M prompt read 9% faster (334.7 s) and the decode at 1M was 7% slower (25.8 steps a second against 27.7),
one run each.
