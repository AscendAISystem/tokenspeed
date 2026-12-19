# Deploying Llama-3.2-1B-Instruct on Ascend NPU

This runbook walks through serving Llama-3.2-1B-Instruct on Ascend NPUs with
TokenSpeed. It pairs with the model-level notes in
[Recipes: Llama-3.2 on Ascend NPU](../recipes/models.md#llama-32-on-ascend-npu)
and the parameter reference in
[Server configuration](../configuration/server.md).

## Prerequisites

- Linux on aarch64.
- Ascend NPU hardware (validated on 910B3 / A2 devices only; other Ascend
  generations are outside the validated set).
- CANN 9.2.0 installed at `/usr/local/Ascend/cann-9.2.0`. Set
  `TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0` explicitly: the install
  script defaults to CANN 9.0.0, so omitting it builds against the wrong tree.
- A Python 3.12.15 virtual environment with PyTorch 2.14.0+cpu and a matching
  `torch_npu` 2.14.0 build. Use matching PyTorch and `torch_npu` versions.
- Transformers 5.12.0.
- Triton 3.5.0 and Triton-Ascend 3.2.1.
- A TokenSpeed checkout that also contains the `tokenspeed-kernel` and
  `tokenspeed-kernel-npu` source trees next to `python/`.
- Build prerequisites for `tokenspeed-engine` when it is compiled from source:
  a Rust toolchain (`cargo`), CMake, OpenSSL development headers, Python
  development headers, and network access to fetch the pinned xgrammar source.
  See [`tokenspeed-engine/README.md`](../../tokenspeed-engine/README.md#building)
  for the full list.
- The Llama-3.2-1B-Instruct checkpoint on local disk.
- For `--enable-memory-saver`: `torch-npu-memory-saver==0.1.6` plus the five
  memory-saver environment variables listed under
  [Configure the environment](#configure-the-environment). Deployment
  prerequisites (PTA backports, protocol 3, policies) are in
  [Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md).
- For two-card TP2/DP2: two NPUs exposed through `ASCEND_RT_VISIBLE_DEVICES`
  and a resolvable local hostname (`getent hosts $(hostname)` succeeds), or
  an explicit `--dist-init-addr`; see
  [Two-NPU TP2 and DP2](#two-npu-tp2-and-dp2).

The dense Llama model implementation covers the canonical Llama-2 / Llama-3 /
Llama-3.1 / Llama-3.2 family whose config declares `LlamaForCausalLM`. Only
the Llama-3.2-1B-Instruct weights are validated on this path; other model
sizes are unverified.

## Install the Ascend dependencies

From the repository root, inside a clean activated venv:

```bash
TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0 test/ci_system/install_triton_ascend.sh
```

The script defaults `TOKENSPEED_CANN_ROOT` to `/usr/local/Ascend/cann-9.0.0`;
always set it explicitly for Llama-3.2. Each pip step uses
`TOKENSPEED_PIP_TIMEOUT` (default `600` seconds). The install is incomplete if
the `scheduler` build-isolation dependency download times out; retry with
network/mirror access or an offline wheelhouse (for example
`PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheels`), raising
`TOKENSPEED_PIP_TIMEOUT` when needed.

The script installs the Python dependencies and installs
`tokenspeed-kernel-npu`, `tokenspeed-scheduler`, `tokenspeed-engine`,
`tokenspeed-kernel/python`, and `python` from this checkout in editable mode.
Verify the installed packages:

```bash
python -c "import tokenspeed, tokenspeed_kernel, tokenspeed_kernel_npu, tokenspeed_engine"
python -c "import importlib.metadata as m; assert m.version('tokenspeed-scheduler') == '0.1.58'"
```

Verify the `tokenspeed-engine` native artifacts exist (`_native.abi3.so`,
`_host.abi3.so`, `bin/ts-host`); rebuild them from source when missing:

```bash
pip install -e ./tokenspeed-engine --no-build-isolation
```

Finally confirm that `python -m tokenspeed.cli env` succeeds after sourcing
CANN and setting `PYTHONPATH` as shown in
[Configure the environment](#configure-the-environment).

Do not substitute the PyPI `tokenspeed-engine` wheel: the published wheel
lacks `SharedL2Config`, which the current runtime imports.

## Configure the environment

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="${PWD}/python:${PWD}/tokenspeed-kernel/python:${PWD}/tokenspeed-kernel-npu/python:${PYTHONPATH:-}"
```

- `ASCEND_RT_VISIBLE_DEVICES` selects which physical NPU TokenSpeed sees.
  For two-card runs, expose two cards (for example `0,1`).
- Set `TOKENSPEED_CANN_ROOT` when CANN is installed outside the default
  `/usr/local/Ascend/cann-9.2.0` path.

When using `--enable-memory-saver`, also install
`torch-npu-memory-saver==0.1.6` and export the five memory-saver variables:

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TORCH_HCCL_ZERO_COPY=0
export TASK_QUEUE_ENABLE=1
export ASCEND_LAUNCH_BLOCKING=0
```

Keep backend autoload enabled and leave `PYTORCH_NO_NPU_MEMORY_CACHING` unset
or `0`. The Memory Saver deployment prerequisites and policies (matching PTA
backports, protocol 3, wake order) are documented in
[Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md).

Before starting the server, raise the locked-memory limit:

```bash
ulimit -l unlimited
```

This is required. Containers default to a max locked memory of only 64 KiB,
and Ascend pinned host buffers (Host L2/L3, KV staging) fail to allocate with
`aclrtMallocHostWithCfg 207001 / EL0018 Resource_Error_Insufficient_Host_Memory`.
Set `ulimit -l unlimited` in the same shell before launching the server. On a
shared host with tight memory, the allocation can fail transiently; confirm
`ulimit -l`, retry, or switch to an idle NPU card. For single-card local tests,
bind the server with `--host 127.0.0.1`. Multi-card launches require the local
hostname to resolve (`getent hosts $(hostname)` succeeds); if it does not, add
a minimal hosts entry (for example `127.0.0.1 <hostname>`) or pass an explicit
`--dist-init-addr` (see [Two-NPU TP2 and DP2](#two-npu-tp2-and-dp2)).

Check the environment:

```bash
python -m tokenspeed.cli env
```

The output should list the visible NPU and the dependency versions, and include
the `ulimit -l (soft)` line.

## Start the server

```bash
ulimit -l unlimited

python -m tokenspeed.cli serve <path-to>/Llama-3.2-1B-Instruct \
  --served-model-name llama-3.2 \
  --device npu \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --attention-backend mha \
  --sampling-backend greedy \
  --tensor-parallel-size 1 \
  --enforce-eager \
  --disable-pdl \
  --disable-prefill-graph \
  --disable-autotune \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --max-total-tokens 16384 \
  --chunked-prefill-size 4096 \
  --load-format auto \
  --enable-output-logprobs \
  --reasoning-parser passthrough \
  --host 0.0.0.0 \
  --port 31889
```

`--disable-pdl` is a hard requirement for `--device npu`. Startup validation
rejects the launch with `NPU execution requires --disable-pdl` when it is
missing.

The command above is the validated eager baseline (`--enforce-eager`).
Decode ACL Graph capture/replay is also validated without `--enforce-eager`
using `--max-cudagraph-capture-size 4 --cudagraph-capture-sizes 1 2 4`
(keep `--disable-prefill-graph`; prefill graphs remain unvalidated). Warmup and
performance are not claimed.

For single-card local testing, replace `--host 0.0.0.0` with `--host 127.0.0.1`.
Multi-card launches need hostname resolution as described in
[Two-NPU TP2 and DP2](#two-npu-tp2-and-dp2).

### Memory saver

Memory saver is opt-in and requires an explicit weight policy. The validated
single-card configuration (V18) adds:

```bash
ulimit -l unlimited

python -m tokenspeed.cli serve <path-to>/Llama-3.2-1B-Instruct \
  --served-model-name llama-3.2 \
  --device npu \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --attention-backend mha \
  --sampling-backend greedy \
  --tensor-parallel-size 1 \
  --enable-memory-saver \
  --weight-memory-policy cpu_backup \
  --acl-graph-memory-policy discard \
  --enable-rl \
  --disable-pdl \
  --disable-prefill-graph \
  --disable-autotune \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --max-total-tokens 16384 \
  --chunked-prefill-size 4096 \
  --load-format auto \
  --host 0.0.0.0 \
  --port 31889
```

This requires `torch-npu-memory-saver==0.1.6` and the five memory-saver
environment variables from
[Configure the environment](#configure-the-environment).
`--weight-memory-policy cpu_backup` restores original parameters on wake;
`discard` avoids the host copy and requires a complete weight update before
generation. `--enable-rl` exposes the gateway's `/v1/rl` control routes used
for release and resume. See
[Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md) for
deployment prerequisites, policies, and wake order.

### Two-NPU TP2 and DP2

Two-NPU serving requires `ASCEND_RT_VISIBLE_DEVICES` to expose two cards (for
example `export ASCEND_RT_VISIBLE_DEVICES=0,1`) and the local hostname to
resolve: `getent hosts $(hostname)` must return an address. If it does not,
add a minimal hosts entry (for example `127.0.0.1 <hostname>`) or pass an
explicit `--dist-init-addr`. DP2 always requires an explicit
`--dist-init-addr`; a single-node launch with `--data-parallel-size > 1` fails
when it is omitted.

TP2 (attention TP, dense TP, and LM-head TP all at 2):

```bash
ulimit -l unlimited

python -m tokenspeed.cli serve <path-to>/Llama-3.2-1B-Instruct \
  --served-model-name llama-3.2 \
  --device npu \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --attention-backend mha \
  --sampling-backend greedy \
  --tensor-parallel-size 2 \
  --dense-tp-size 2 \
  --lm-head-tp-size 2 \
  --disable-pdl \
  --disable-prefill-graph \
  --disable-autotune \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --max-total-tokens 16384 \
  --chunked-prefill-size 4096 \
  --load-format auto \
  --host 0.0.0.0 \
  --port 31889
```

DP2 (attention data parallelism with attention TP 1):

```bash
ulimit -l unlimited

python -m tokenspeed.cli serve <path-to>/Llama-3.2-1B-Instruct \
  --served-model-name llama-3.2 \
  --device npu \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --attention-backend mha \
  --sampling-backend greedy \
  --data-parallel-size 2 \
  --attn-tp-size 1 \
  --dist-init-addr 127.0.0.1:29500 \
  --disable-pdl \
  --disable-prefill-graph \
  --disable-autotune \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --max-total-tokens 16384 \
  --chunked-prefill-size 4096 \
  --load-format auto \
  --host 0.0.0.0 \
  --port 31889
```

Port slots: choose a free HTTP `--port` for each running instance (the
validated runs used `31889`, and `31891` for a neighboring slot), and for DP2
choose a free `--dist-init-addr` base port. The `--dist-init-addr` port is the
base of a small control-plane port cluster (the rendezvous port plus nearby
derived ports); on a single node a busy cluster is scanned forward in steps of
10, so give each concurrent instance its own free cluster and HTTP port. On a
shared host, the validated two-card runs also set
`HCCL_NPU_SOCKET_PORT_RANGE=53300-53399` to keep HCCL sockets in a dedicated
range.

## Verify the server

Check readiness:

```bash
curl -fsS http://127.0.0.1:31889/readiness
```

Send a chat completion request:

```bash
curl http://127.0.0.1:31889/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "llama-3.2",
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

## Validated matrix

- Single NPU: eager serving (V1), decode ACL Graph capture/replay (V2),
  prefix cache, Host L2 KV store, Host L3 memory store, disk tier, chunked
  prefill, mixed batch/overlap, retraction, memory saver (V18; deployment
  prerequisites in
  [Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md)), grammar,
  observability, long context (`--max-model-len 8192`).
- Two NPUs: TP2 (`--tensor-parallel-size 2 --dense-tp-size 2
  --lm-head-tp-size 2`) and DP2 attention data parallelism
  (`--data-parallel-size 2 --attn-tp-size 1` with explicit
  `--dist-init-addr`). Larger parallel sizes are unverified.
- Sampling: greedy and `ascend_full` probability sampling. `ascend_full` was
  exercised only through the portable Torch fallback; the native `flash_ops`
  path is not tested. The default command above uses greedy.
- Config/library gates (configuration parsing and fail-closed checks only, not
  functional availability): Shared L2 config contract (V8), full-vocabulary
  binary top-k (V21; F33 fails closed on Llama-3.2-1B because vocab size 128256
  is not divisible by the blockwise width 32768), and `--numerics rl-bitwise`
  (V23; F36 fails closed on Llama-3.2). None of these gates claims feature
  support on this path.
- Not supported/validated: pipeline parallelism, Shared L2 data path (gate
  check only), peer prefix, PD/EPD disaggregation, weight/KV-cache
  quantization, prefill ACL Graph, online weight update execution (see below),
  and performance/accuracy claims (Phase 6 precision/performance validation is
  not run).

## Supported scope and known limitations

- NPU runs unquantized BF16 original weights (leave `--quantization` unset)
  with a BF16 KV cache (`--kv-cache-dtype auto` or `bfloat16`). Other
  quantization formats and KV-cache precisions are rejected by NPU startup
  validation.
- `--load-format runai_streamer` is rejected on NPU. The CLI accepts `auto`,
  `safetensors`, `pt`, `runai_streamer`, `npcache`, `dummy`, and `extensible`;
  NPU validation only rejects `runai_streamer`. This guide only exercises
  `auto`, so the other non-rejected formats are unvalidated on NPU.
- `--gpu-memory-utilization` defaults to `0.95` on NPU and is expressed as a
  fraction of the device HBM. `--kv-cache-quant-method` must stay `none`.
  `--base-gpu-id` and `--gpu-id-step` address logical NPU ordinals exposed by
  `ASCEND_RT_VISIBLE_DEVICES`; `--base-gpu-id` must be smaller than the visible
  device count.
- Peer prefix sharing (`--peer-prefix-*`) and PD/EPD disaggregation
  (`--disaggregation-mode`) depend on an Ascend-compatible
  `tokenspeed-mooncake` transport engine; it is not supported or validated in
  the current environment.
- The NPU data path for a Shared L2 pool is not implemented or validated. V8
  only checks the `--shared-l2-config` configuration contract and conflict
  rejection; do not assume Shared L2 pool support on this path.
- Full-vocabulary binary top-k (`--full-vocab-top-k`, F33) and `--numerics
  rl-bitwise` (F36) are config/library gate checks only (V21/V23). On
  Llama-3.2-1B-Instruct both fail closed: vocab size 128256 is not divisible by
  the blockwise logprob block width (32768), and Llama-3.2 is not in the
  verified `rl-bitwise` model list. Neither check demonstrates functional
  availability on this model.
- Online weight update (`--model-update-config` / `--model-update-sdk-module` /
  `--model-update-engine-type` / `--model-update-draft-weights`, F26): only
  the configuration contract and lazy SDK import are validated (V19); an
  actual `update_weights_from_mooncake` requires an external Model Updater SDK
  and Mooncake weight store, which is not exercised here.
- Reasoning/tool-call parsing (F29): the default command's
  `--reasoning-parser passthrough` argument is accepted; `--tool-call-parser`
  is not validated on this path.
- Memory saver deployment prerequisites (`torch-npu-memory-saver==0.1.6`, the
  five environment variables, PTA backports and policies) are documented in
  [Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md).
- Pipeline parallelism (`--pipeline-parallel-size > 1`) is not supported or
  validated on NPU for this runbook. The runtime only enables pipeline
  parallelism for the `prefill` role, which requires PD/Mooncake.
- `flash_ops`-backed native sampling is not tested in this environment;
  `ascend_full` was exercised only through the portable Torch fallback
  (graph-safe, slower). The default command uses greedy decoding
  (`--sampling-backend greedy`).

## Troubleshooting

- **`aclrtMallocHostWithCfg` fails with `207001` /
  `EL0018 Resource_Error_Insufficient_Host_Memory`.** The process could not
  allocate an Ascend pinned host buffer. Run `ulimit -l unlimited` in the same
  shell before starting the server; containers default to 64 KiB of locked
  memory. Large Host L2/L3 or KV staging allocations need more.
- **Startup refuses with `NPU execution requires --disable-pdl`.** Add
  `--disable-pdl` to the `--device npu` command.
- **Host pinned memory allocation fails or times out.** Shared host memory may
  be under transient pressure. Confirm `ulimit -l` reports unlimited, retry,
  or move the server to an idle NPU card. For single-card local tests bind
  `--host 127.0.0.1`.
- **Two-card startup cannot resolve the hostname or rendezvous.** Run
  `getent hosts $(hostname)`. If it does not resolve, add a minimal hosts
  entry (for example `127.0.0.1 <hostname>`) or pass an explicit
  `--dist-init-addr 127.0.0.1:<free-port>` (DP2 always requires it). For
  single-card local tests, use `--host 127.0.0.1`.
- **Installation times out during the `scheduler` build-isolation download.**
  Retry with network/mirror access or an offline wheelhouse
  (`PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheels`), and raise
  `TOKENSPEED_PIP_TIMEOUT` (default 600 seconds) if needed.
- **`ModuleNotFoundError: No module named 'tokenspeed_engine._native'` or
  `ImportError: cannot import name 'SharedL2Config'`.** The environment is
  missing the locally built `tokenspeed-engine` artifacts or is using the PyPI
  wheel. Run `pip install -e ./tokenspeed-engine --no-build-isolation` (or
  re-run `test/ci_system/install_triton_ascend.sh` with
  `TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0`).
- **No NPU in `python -m tokenspeed.cli env`.** Confirm CANN is sourced
  (`source /usr/local/Ascend/cann-9.2.0/set_env.sh`),
  `ASCEND_RT_VISIBLE_DEVICES` is set, and `torch_npu` is installed in the
  active venv.
