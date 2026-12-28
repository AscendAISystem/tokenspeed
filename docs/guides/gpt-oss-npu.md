# Deploying GPT-OSS-20B on Ascend NPU

This runbook walks through serving GPT-OSS-20B on Ascend NPUs with TokenSpeed.
It pairs with the model-level notes in
[Recipes: GPT-OSS-20B on Ascend NPU](../recipes/models.md#gpt-oss-20b-on-ascend-npu)
and the parameter reference in
[Server configuration](../configuration/server.md).

## Prerequisites

- Ascend NPU hardware (validated on 910B3 / A2 devices, one or more cards).
- CANN 9.2.0 installed at `/usr/local/Ascend/cann-9.2.0`.
- A Python 3.11 virtual environment with PyTorch 2.10.0 and `torch_npu`
  2.10.0. Use matching PyTorch and `torch_npu` builds.
- Triton 3.5.0 and Triton-Ascend 3.2.2.
- Transformers 5.12.0.
- A TokenSpeed checkout that also contains the `tokenspeed-kernel` and
  `tokenspeed-kernel-npu` source trees next to `python/`.
- Build prerequisites for `tokenspeed-engine` when it is compiled from source:
  a Rust toolchain (`cargo`), CMake, OpenSSL development headers, Python
  development headers, and network access to fetch the pinned xgrammar source.
  See [`tokenspeed-engine/README.md`](../../tokenspeed-engine/README.md#building)
  for the full list.
- The GPT-OSS-20B MXFP4 checkpoint.

The other Ascend recipes in this repository baseline CANN 9.0.0. Set
`TOKENSPEED_CANN_ROOT` when CANN is installed outside the default
`/usr/local/Ascend/cann-9.0.0` path.

## Install the Ascend dependencies

From the repository root, inside the activated venv:

```bash
test/ci_system/install_triton_ascend.sh
```

The script installs the Python dependencies and builds `tokenspeed-engine`
from this checkout in editable mode. It defaults to Triton-Ascend 3.2.1; the
GPT-OSS-20B validation used 3.2.2, so request it explicitly when needed:

```bash
TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0 \
TOKENSPEED_TRITON_ASCEND_VERSION=3.2.2 \
test/ci_system/install_triton_ascend.sh
```

Set `TOKENSPEED_CANN_ROOT` here as well as when sourcing the environment: the
script defaults to `/usr/local/Ascend/cann-9.0.0`, so omitting it builds the
Ascend dependencies against the wrong CANN tree.

Do not substitute the PyPI `tokenspeed-engine 0.1.1` package: it lacks
`SharedL2Config`, which the current runtime imports.

## Configure the environment

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0          # two ids for TP2/EP2
export PYTHONPATH="${PWD}/python:${PWD}/tokenspeed-kernel/python:${PWD}/tokenspeed-kernel-npu/python:${PYTHONPATH:-}"
```

- `ASCEND_RT_VISIBLE_DEVICES` selects which physical NPUs TokenSpeed sees.
- Set `TOKENSPEED_CANN_ROOT` when CANN is installed outside the default path.
- `TOKENSPEED_NPU_GRAPH_STRICT=1` makes the runtime fail instead of warn when
  an ACL graph is replayed without dispatch records, so a v2 attention graph
  (sink / sliding window) cannot silently reuse the capture-time KV length.
  Leave it unset to keep the warning and the v1 `actual_seq_lengths_kv`
  fallback.
- `TOKENSPEED_NPU_MXFP4_CACHE_DEQUANT` opts into caching the BF16
  dequantization of MXFP4 weights on NPU device memory. It is off by default;
  set it to `1` to reuse the expansion across calls while the source weight
  stays alive. The cache holds the full BF16 weight, about 40 GB for the 20B
  model on one device, so enable it only for TP/EP-sharded runs that keep a
  share of the weights or for small weights whose repeated expansion dominates.

## Start the server

```bash
python -m tokenspeed.cli serve openai/gpt-oss-20b \
  --served-model-name gpt-oss-20b \
  --device npu \
  --quantization mxfp4 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --attention-backend mha \
  --sampling-backend greedy \
  --tensor-parallel-size 1 \
  --disable-pdl \
  --disable-prefill-graph \
  --max-model-len 4096 \
  --chunked-prefill-size 2048 \
  --max-num-seqs 4 \
  --max-total-tokens 16384 \
  --host 0.0.0.0 \
  --port 8000
```

Keep `--disable-pdl` (a hard NPU requirement) and `--disable-prefill-graph`
(the validated recipe runs prefill eagerly). Do not pass `--enforce-eager`,
because that would also disable the decode ACL Graph.

For TP2, expose two NPUs and add
`--tensor-parallel-size 2 --dense-tp-size 2 --moe-tp-size 2`. For EP2, use
`--tensor-parallel-size 2 --ep-size 2` instead.

EP8 runs on all eight NPUs and was validated on 910B3:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m tokenspeed.cli serve openai/gpt-oss-20b \
  --served-model-name gpt-oss-20b \
  --device npu \
  --quantization mxfp4 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --attention-backend mha \
  --sampling-backend greedy \
  --tensor-parallel-size 8 \
  --ep-size 8 \
  --moe-tp-size 1 \
  --disable-pdl \
  --disable-prefill-graph \
  --max-model-len 4096 \
  --chunked-prefill-size 2048 \
  --max-num-seqs 4 \
  --max-total-tokens 16384 \
  --host 0.0.0.0 \
  --port 8000
```

GPT-OSS-20B has 32 experts, so EP8 keeps four experts per rank. Keep
`--moe-tp-size 1`; the expert split comes from `--ep-size`.

`--all2all-backend deepep` is unavailable on NPU: DeepEP depends on the
NVSHMEM transport and has no NPU implementation. TokenSpeed rewrites the
requested backend to the backend-neutral HCCL path (`a2a_backend` becomes
`none`) and logs a one-time warning at startup. Expert parallelism still works
over HCCL.

A quick smoke test after startup:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-oss-20b",
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

## Known limitations

- 910B3 has no native MXFP4 compute. `--quantization mxfp4` loads the
  checkpoint and dequantizes the weights to BF16, so results stay numerically
  equivalent while throughput is lower than native MXFP4 hardware. See
  [Recipes: GPT-OSS-20B on Ascend NPU](../recipes/models.md#gpt-oss-20b-on-ascend-npu)
  for the full note.
- FP8 KV cache is not supported. `--kv-cache-dtype fp8` fails in
  `fused_fp8_set_kv_buffer` with a BiSheng/LLVM compile error
  (`unsupported datatype for arith::TruncFOp to hfusion`); keep
  `--kv-cache-dtype auto` (BF16 KV).
- A single card launched with `--max-model-len 131072` does not reach the full
  window: the KV cache configuration caps the effective single-request input at
  about 122,366 tokens, and the server logs
  `cache=122367 model=131072 effective=122367 max_input=122366`. Raise the KV
  cache budget to cover longer prompts.

## Troubleshooting

- **`ImportError: cannot import name 'SharedL2Config'`.** The environment is
  using the PyPI `tokenspeed-engine 0.1.1` wheel. Re-run
  `test/ci_system/install_triton_ascend.sh` so the engine is built from this
  checkout.
- **Startup refuses with "NPU execution requires --disable-pdl".** `--device
  npu` requires `--disable-pdl`; the server validates this at startup and
  exits otherwise.
- **No decode ACL Graph is captured.** Check that `--enforce-eager` is absent.
  It disables the decode graph on NPU.
- **`ascend_full` is slower than native sampling or logs a `flash_ops`
  unavailable warning.** The external `flash_ops` package is not included or
  installed, so native `flash_ops` sampling is not supported here and
  `ascend_full` uses the portable Torch fallback instead (graph-safe, slower).
  Use `--sampling-backend greedy` and send `temperature=0` for deterministic
  serving.
- **No NPU in `python -m tokenspeed.cli env`.** Confirm CANN is sourced,
  `ASCEND_RT_VISIBLE_DEVICES` is set, and `torch_npu` is installed in the
  active venv.
