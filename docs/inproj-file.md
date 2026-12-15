# The input projections, made ahead of time (`K31_INPROJ_DIR`, 1.11)

Each of Kimi K3.1's 69 linear-attention (KDA) layers starts with one large projection: 7,168 inputs to 49,376 outputs
(the layer's q, k, v, output gate, f_a and beta, which vLLM joins into one matrix, `in_proj_qkvgfab`). The engine keeps
it in 4-bit MXFP4 for DeepGEMM's FP8 x FP4 GEMM. Up to 1.10.1 it rounded the weights to that grid at start-up, each
weight to the nearest value (DeepGEMM's `per_token_cast_to_fp4`).

1.11 can load the same projections rounded more carefully, from a folder made ahead of time. For each layer the inputs
it sees on held-out text were collected (106 windows of 2,048 tokens: chat, code, math, science, structured text, web
pages and wiki articles in many languages, none of them in the texts the closeness is measured on). From their
statistics, each block of 32 weights gets the power-of-two scale under which its rounding errors matter least, and
then the weights are rounded one input column at a time, each column's rounding error carried into the columns not yet
rounded, so that the errors cancel in what the layer computes rather than weight by weight
([GPTQ](https://arxiv.org/abs/2210.17323), Frantar et al.). The result is the same kind of tensor: the same bytes, the
same layout and the same GPU program, so speed and memory do not change; only the 4-bit codes and the scales differ.

## What it is worth

Measured on one DGX Station on 12-15, profile `default`, the KLD harness as in
[Measuring KLD](../README.md#measuring-kld): two starts without the folder and one with it in between, the same day
(lower is closer).

| | without (two starts) | with | difference (mean of the two without, minus with) |
|---|---|---|---|
| KLD on fixed text (32 sequences, generated rows) | 0.0409, 0.0406 | 0.0393 | 0.0014 (3.6%); the two starts without it differ by 0.0003 |
| KLD over the last 4,097 tokens of six long prompts | 0.0494, 0.0473 | 0.0456 | 0.0028 (5.7%); 0.0021 between the two |
| the same, decoded rows | 0.0376, 0.0365 | 0.0349 | 0.0021 |
| the same, rows inside the prompts | 0.0639, 0.0606 | 0.0587 | 0.0035 |
| engine steps a second at 1 / 2 / 4 conversations | 30.65 / 40.29 / 49.38 and 30.55 / 40.77 / 51.46 | 30.87 / 41.07 / 47.94 | within the two starts' own spread (one 60-second run each) |

In the reference runner, with the model's other weights kept closer to the official ones (8-bit), the plain rounding
of these projections cost 0.0033 KLD, and the folder's rounding removes 69% of that (95% interval 64% to 75%).

## The folder

`inproj/` in the model data's download, 70 files, 12.97 GB:

| file | what |
|---|---|
| `manifest.json` | the format (`k31-inproj-v1`), the six pieces, and for each of the 69 layers: its file, size, SHA-256, rows, and the SHA-256 of every 64th row of the official checkpoint's weight it was made from |
| `inproj-L<i>.safetensors` | for each piece: `<piece>.codes`, two 4-bit codes a byte, and `<piece>.e8`, one exponent byte per 32 inputs (the scale is 2 to the power e8 - 127) |

## How the engine uses it

- `K31_INPROJ_DIR` unset (the default): the engine looks for `inproj/` beside the stripped model, where the download
  puts it. If it is there, it is used; if not, the engine starts as 1.10.1 did and its log says how to fetch it.
- `K31_INPROJ_DIR=/some/folder`: that folder. A folder named this way without its `manifest.json` stops the start.
- `K31_INPROJ_DIR=0`: the plain rounding, as in 1.10.1.

At every start the engine reads each file once, on a thread of its own a layer ahead of its use (the load waited 0.3 s
for it in the measurement above), and checks, for every layer:

| check | what it catches |
|---|---|
| the file's size and SHA-256 against the manifest | a damaged or unfinished copy, a changed file |
| its contents: the format, the six pieces and their shapes | a file of another kind |
| the SHA-256 of every 64th row of the model's own weight against the manifest's | a folder made for another checkpoint or revision |
| those rows' codes, decoded piece by piece, within a loose distance of the weights (relative squared error under 0.5; the plain rounding reads about 0.014, the folder's codes 0.016 to 0.035) | another layer, or the pieces in another order |
| after the load: every layer of the folder used once | a profile whose input projections are not in MXFP4 |

A failed check stops the start with a message that names the file or the layer; the engine never falls back to the
plain rounding by itself. Then it logs one line: `K31_INPROJ_DIR: the KDA input projection of 69 layers from /inproj
(rule c, manifest ...)`, with the bytes read and the time the load waited for them.

`engine/store/inproj_pack.py check DIR MODEL_DIR` checks a folder the same way against a checkpoint, without a GPU.
The tools that make the folder from the statistics are not part of this release; the download is the way to get it.
