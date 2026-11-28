<h1 align="center">l3m</h1>

<p align="center">Tiny language models that never touch DRAM.</p>

<p align="center">
  <a href="https://github.com/fpedd/l3m/actions/workflows/checks.yml"><img src="https://img.shields.io/github/actions/workflow/status/fpedd/l3m/checks.yml?branch=main&label=checks" alt="Checks"></a>
  <a href="https://github.com/fpedd/l3m/blob/main/LICENSE"><img src="https://img.shields.io/github/license/fpedd/l3m" alt="License"></a>
  <img src="https://img.shields.io/badge/C11-GCC%20%7C%20clang-blue" alt="C11">
</p>

l3m is a minimal inference engine that keeps small language models entirely in CPU cache. Each
core of a modern desktop CPU reads its L2 and L3 at around 100 GB/s, so 16 cores together
stream about 1.6 TB/s. Dual-channel DDR5 delivers 60 to 90 GB/s, shared by all of them. So a
model that stays in cache can be read many times faster than one in DRAM. l3m shards every
weight matrix across the cores until each shard fits in its core's cache, then streams the
weights from there on every token. For models that fit, token generation runs 3 to 5 times
faster than llama.cpp on the same cores. l3m runs on Linux, on x86-64 CPUs with AVX2.

## Quick start

From the command line:
```bash
make all
uv run l3m-export stories15M # HF weights -> stories15M.l3m (bf16, 29 MiB)
./l3m generate stories15M.l3m -p "Once upon a time" -n 200
```

Or from Python:
```python
import l3m
m = l3m.Model("stories15M.l3m")
prompt = "Once upon a time"
response = m.decode(m.generate(m.encode(prompt), 200))
print(prompt + response)
```

`models/` holds specs for various models, including stories15M and SmolLM2-135M. To make sure a model
really runs from cache, the loader refuses a model that does not fit the cache budget. If you hit
that limit, `--ctx 128` shrinks the KV cache, and `--force` loads the model anyway. `./l3m hw` shows
each core's budget, and `./l3m check stories15M.l3m` compares the output against the fp32 reference.

## Results

For the models that fit the CPU caches, llama.cpp streams the weights at 80 to 140 GB/s, where
l3m reaches 330 to 500 GB/s: each core keeps the same rows from token to token, and the cores
synchronize 4 times per layer. As a sanity check, `--cold` evicts l3m's weights before every
token, which makes it 6 to 8 times slower. Once a model outgrows the cache, the lead shrinks
toward what the memory bus allows.

| model                              | cores | l3m tok/s | llama.cpp tok/s | speedup | l3m from DRAM |
| ---------------------------------- | ----: | --------: | --------------: | ------: | ------------: |
| stories15M bf16                    |     8 |    15,300 |           3,180 |    4.8x |          1.1% |
| stories15M q8_0                    |     8 |    20,300 |           5,200 |    3.9x |          0.5% |
| stories42M q8_0                    |    16 |    10,700 |           3,120 |    3.4x |          1.6% |
| stories110M q4_0, ctx 128          |    16 |     5,800 |           1,340 |    4.3x |          3.3% |
| SmolLM2-135M q8_0, ctx 256, forced |    16 |       530 |             430 |    1.2x |           72% |

Measured on a Ryzen 9 7950X (16 cores, 2 x 32 MiB L3, DDR5-5600) with
`bench/vs_llamacpp.py <file.l3m> <file.gguf> --cores 0-7` (or `0-15`, plus `--ctx` or `--force`):
256 greedy tokens, median of 7 runs, llama.cpp at its best thread count. Every model is exported
with `--head-dtype` equal to its `--dtype`. llama.cpp (master of 2026-09-25) runs GGUFs of the same
dtypes, made with `llama-quantize --pure`. "From DRAM" is machine-wide memory-controller reads
as a share of the weight bytes l3m streams per token (`sudo ./l3m bench`). Against fp32, bf16
and q8_0 stay within 0.2% perplexity, and q4_0 costs stories110M 1.8% (`bench/ppl.py`).

### AMD EPYC 9555P

One 64-core EPYC 9555P has eight 32 MiB L3 caches. Each row uses consecutive physical cores starting
at CPU 0, a 256-token context, and the median of seven decode runs with `-n 256`. l3m uses AVX-512
and greedy decoding. In cold runs, l3m flushes weights before each token and subtracts the mean time
workers spend flushing and synchronizing from elapsed time.
CPU-only llama.cpp (`8e23278`) uses synthetic token IDs with `llama-bench -p 0`. Its column shows
the best median among powers of two up to the l3m core count and the full count. Both engines use
the same checkpoints and matrix dtypes, including the tied output head. l3m calibrates q4_0 at export.

| model | l3m cores | l3m tok/s | l3m cold tok/s | llama.cpp threads | llama.cpp tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| stories15M bf16 | 8 | 13,992 | 3,325 | 8 | 3,807 |
| stories15M q8_0 | 8 | 19,877 | 5,663 | 8 | 7,685 |
| stories42M q8_0 | 16 | 9,223 | 3,719 | 16 | 2,682 |
| stories110M q4_0 | 24 | 5,482 | 3,091 | 24 | 1,387 |
| stories110M q8_0 | 32 | 4,398 | 2,466 | 32 | 1,312 |
| SmolLM2-135M q8_0 | 48 | 2,123 | 1,432 | 32 | 650 |

In a separate five-run placement sweep, stories15M q8_0 ran at 19,699 tok/s on eight cores sharing
one L3 and 12,079 tok/s on one core from each of the eight L3s.

## Prior work

The closest prior work is
[Cache-Resident LLM Inference in GB-Scale Last-Level Caches](https://arxiv.org/abs/2606.25353)
(Zhang et al., 2026). It holds INT8 weights in the 1152 MB L3 of EPYC 9684X sockets, shards
each matmul by output channel across a socket's cores and pipelines layers across servers. On
Llama-3.2-3B and Llama-2-7B it reports 2 to 11.5x lower time per token than llama.cpp. However,
I could not find any public code for it. This project, l3m, is partly inspired by it: the same
output-sharded, cache-resident matmul, on one consumer CPU and open source. SRAM-based accelerators
such as the Cerebras wafer-scale engine, Groq's LPU and d-Matrix's Corsair apply a similar
"entire model in SRAM" idea to achieve blazing fast inference.

## Tests

```bash
make test                                                  # kernels, then their throughput
uv sync --extra dev && uv run pytest                       # engine, exporter, tokenizer
uv sync --extra dev --extra hf && uv run pytest -m network # real weights against transformers
```

## License

Copyright 2026 Fabian Peddinghaus. Licensed under the MIT License. See [LICENSE](LICENSE).
