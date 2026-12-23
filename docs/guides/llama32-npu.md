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
- CANN 9.2.0 installed at `/usr/local/Ascend/cann-9.2.0`. Export
  `TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0` (the installer defaults to
  this path and fails if its `set_env.sh` is missing).
- Python 3.12 (validated 3.12.15) available as `python3`
  (`TOKENSPEED_PYTHON_BIN`) for the installer to create a fresh virtual
  environment. The pinned lock installs PyTorch 2.14.0+cpu with matching
  `torch_npu` 2.14.0.
- Before running the installer, run `ulimit -l unlimited` in the same shell.
  Containers default to a 64 KiB locked-memory limit; the installer ends by
  running `test/ci_system/verify_triton_ascend.py`, which allocates Ascend
  pinned host memory and fails with `aclrtMallocHostWithCfg 207001 / EL0018`
  when the limit is insufficient. Keep the same limit in the serving shell.
- Transformers 5.12.0.
- Triton 3.5.0 and Triton-Ascend 3.2.1. `pip` metadata reports
  `triton==3.5.0`; because `triton-ascend==3.2.1` is installed last and
  overlays its runtime files, `triton.__version__` at runtime reports `3.2.0`
  (the Triton-Ascend verification output also reports `'triton': '3.2.0'`).
- A TokenSpeed checkout that also contains the `tokenspeed-kernel` and
  `tokenspeed-kernel-npu` source trees next to `python/`.
- Build prerequisites for `tokenspeed-engine` when it is compiled from source:
  a Rust toolchain (`cargo`), CMake, OpenSSL development headers, Python
  development headers, and network access to fetch the pinned xgrammar source.
  `CARGO_BUILD_JOBS` (default `8` in the installer) bounds parallel Rust build
  jobs. See
  [`tokenspeed-engine/README.md`](../../tokenspeed-engine/README.md#building)
  for the full list.
- The Llama-3.2-1B-Instruct checkpoint on local disk.
- The pinned lock already installs `torch-npu-memory-saver==0.1.6`. For
  `--enable-memory-saver`, export the five memory-saver environment variables
  listed under
  [Configure the environment](#configure-the-environment). This guide's CANN
  9.2 / PyTorch 2.14 stack already contains the PTA backports listed in
  [Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md); those
  backports apply only to the older CANN 9.0 / PyTorch 2.9 stack, so this stack
  needs only protocol 3, the policies, and the five environment variables.
- For two-card TP2: two NPUs exposed through `ASCEND_RT_VISIBLE_DEVICES` and
  either a resolvable local hostname (`getent hosts $(hostname)` succeeds) or
  an explicit `--dist-init-addr`. For DP2, two visible NPUs and an explicit
  `--dist-init-addr` are always required; see
  [Two-NPU TP2 and DP2](#two-npu-tp2-and-dp2).

The dense Llama model implementation covers the canonical Llama-2 / Llama-3 /
Llama-3.1 / Llama-3.2 family whose config declares `LlamaForCausalLM`. Only
the Llama-3.2-1B-Instruct weights are validated on this path; other model
sizes (including Llama-3.2 3B/11B/Vision) and non-A2 Ascend generations are
unverified.

## Install the Ascend dependencies

The recommended installer is
[`tokenspeed-kernel-npu/scripts/install_ascend_env.sh`](../../tokenspeed-kernel-npu/scripts/install_ascend_env.sh).
It needs a fresh `TOKENSPEED_VENV_DIR` (default `/tmp/tokenspeed-ascend-venv`)
and refuses to reuse an existing one, so delete any previous path first. Run
`ulimit -l unlimited` in the same shell before invoking the installer: the
script checks the limit up front, and its final `verify_triton_ascend.py` step
allocates Ascend pinned host memory, which fails with
`aclrtMallocHostWithCfg 207001 / EL0018` when the limit is the container default
of 64 KiB. From the repository root:

```bash
export TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0
ulimit -l unlimited
export TOKENSPEED_VENV_DIR="${TOKENSPEED_VENV_DIR:-/tmp/tokenspeed-ascend-venv}"
rm -rf "$TOKENSPEED_VENV_DIR"
# Optional for offline installs:
# export TOKENSPEED_WHEELHOUSE=/path/to/wheels
tokenspeed-kernel-npu/scripts/install_ascend_env.sh
```

The script sources CANN's `set_env.sh`, creates a clean venv with
`TOKENSPEED_PYTHON_BIN` (default `python3`), and installs the version-pinned
dependency set from
[`tokenspeed-kernel-npu/scripts/ascend-requirements.lock`](../../tokenspeed-kernel-npu/scripts/ascend-requirements.lock)
with `--no-deps --require-hashes`. The lock pins exact versions with `==` and
carries a `--hash=sha256:...` checksum for every requirement, and the installer
enforces those hashes on every pip step that consumes the lock. The lock
pins `pytest==8.3.2`, avoiding the `pytest>=9`
requirement in `python/pyproject.toml`, and omits the incompatible `torchvision`
dependency; CANN's own `@ file://` packages are left to `set_env.sh`. The lock
also omits `nvidia-cuda-runtime`, `tokenspeed-mooncake` (the validated path
does not include an Ascend-compatible `tokenspeed-mooncake` build), and
`py-spy`, none of which the validated Llama-3.2 NPU path uses.
The installer's validated build-tool set is split across two hash-pinned locks:
six build tools (`setuptools==84.2.1`, `wheel==0.48.0`, `cmake==4.4.4`,
`nanobind==3.1.0`, `scikit-build-core==1.2.0`, `pathspec==1.1.1`) are listed
with `--hash=sha256` in
[`tokenspeed-kernel-npu/scripts/ascend-build-tools.lock`](../../tokenspeed-kernel-npu/scripts/ascend-build-tools.lock)
and installed with `--require-hashes --no-deps --only-binary=:all:`, while the
other four (`packaging==26.4`, `ninja==1.13.2`, `pybind11==3.1.0`,
`tokenspeed-spdlog==1.17.0`) are hash-pinned in `ascend-requirements.lock`; all
ten build tools are therefore hash-verified. Both locks are installed the same
way in online and `TOKENSPEED_WHEELHOUSE` offline modes, and the installer
installs the in-repo editable packages with `--no-build-isolation`, so
repository build-system pins (the upstream defaults `setuptools==83.0.0` /
`tokenspeed-spdlog==1.15.1`) are not used on the validated installer path. It
removes a venv it created if the installation fails.
Each pip step uses `TOKENSPEED_PIP_TIMEOUT` (default `600`
seconds),
`TOKENSPEED_PIP_INDEX_URL` (default
`https://mirrors.aliyun.com/pypi/simple`, overridable via the environment)
passed as `--index-url` and exported as `PIP_INDEX_URL`, `TOKENSPEED_ASCEND_PYPI`
and `TOKENSPEED_PYTORCH_CPU_INDEX_URL` (default
`https://download.pytorch.org/whl/cpu`) passed as `--extra-index-url` and
exported as `PIP_EXTRA_INDEX_URL`, so nested pip invocations inherit the same
mirror configuration. When
`TOKENSPEED_WHEELHOUSE` is non-empty, the installer exports `PIP_NO_INDEX=1`
and `PIP_FIND_LINKS="$TOKENSPEED_WHEELHOUSE"` and passes
`--no-index --find-links "$TOKENSPEED_WHEELHOUSE"`, so every pip invocation
(including nested build-requirement installs) resolves offline from that
directory; provide a complete wheel set there. Pip/wheelhouse mode covers
Python packages only: `tokenspeed-engine` is still built from source
(`cargo build --release --locked`) and fetches the pinned xgrammar source
unless the cargo cache is populated and `FETCHCONTENT_SOURCE_DIR_XGRAMMAR`
points at a local copy; provide those inputs separately for a fully offline
install.

For Triton-Ascend compilation, the script generates a C++20 compiler wrapper at
`$TOKENSPEED_VENV_DIR/bin/g++-cxx20` (rewriting `-std=c++17` to `-std=c++20`
and `-std=gnu++17` to `-std=gnu++20` for PyTorch 2.14 ATen headers) and prints
its path. Use
`CC="$TOKENSPEED_VENV_DIR/bin/g++-cxx20"` only when running Triton JIT
compilation or `test/ci_system/verify_triton_ascend.py` (the installer prefixes
only that verification command with `CC`). Do not export `CC` during
installation or while building `tokenspeed-engine` / `tokenspeed-scheduler`:
their C sources must compile with the default compiler, and using the g++
wrapper breaks C compilation. Reuse this venv's Python
(`$TOKENSPEED_VENV_DIR/bin/python`, or activate the venv) for subsequent serving
commands.

The script then removes stale `tokenspeed-engine` / `tokenspeed-scheduler` build
outputs and reinstalls `tokenspeed-kernel-npu`, `tokenspeed-scheduler`,
`tokenspeed-engine`, `tokenspeed-kernel/python`, and `python` from this checkout
in editable mode with `--no-build-isolation --no-deps`. Before exiting, it
verifies every pinned version in both lock files (112 in
`ascend-requirements.lock` plus 6 in `ascend-build-tools.lock`, 118 total) via
`importlib.metadata` (editable local packages rebuilt from this checkout are
exempt) and fails unless all of the following pass: importing `tokenspeed`,
`tokenspeed_kernel`, `tokenspeed_kernel_npu`, and `tokenspeed_engine`;
verifying `tokenspeed-scheduler==0.1.58`; finding the three `tokenspeed-engine`
native artifacts (`_native*.so`, `_host*.so`, `bin/ts-host`); `python -m
tokenspeed.cli env`; and `test/ci_system/verify_triton_ascend.py`.

To re-check manually with the venv interpreter:

```bash
"$TOKENSPEED_VENV_DIR/bin/python" -c "import tokenspeed, tokenspeed_kernel, tokenspeed_kernel_npu, tokenspeed_engine"
"$TOKENSPEED_VENV_DIR/bin/python" -c "import importlib.metadata as m; assert m.version('tokenspeed-scheduler') == '0.1.58'"
```

If a `tokenspeed-engine` native artifact is missing, rerun the installer against
a fresh venv or rebuild with
`"$TOKENSPEED_VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e ./tokenspeed-engine`.
Do not substitute the PyPI `tokenspeed-engine` wheel: the published wheel lacks
`SharedL2Config`, which the current runtime imports.

`test/ci_system/install_triton_ascend.sh` is kept for the other NPU recipes, but
it is not the Llama-3.2 installer: it does not create a clean venv, use the
pinned lock, or generate the C++20 `CC` wrapper. It editable-installs the
repository packages (including `tokenspeed-engine` and `tokenspeed-scheduler`)
into the active interpreter without cleaning prior build outputs.

## Configure the environment

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export TOKENSPEED_VENV_DIR="${TOKENSPEED_VENV_DIR:-/tmp/tokenspeed-ascend-venv}"
export PYTHONPATH="${PWD}/python:${PWD}/tokenspeed-kernel/python:${PWD}/tokenspeed-kernel-npu/python:${PYTHONPATH:-}"
```

- `ASCEND_RT_VISIBLE_DEVICES` selects which physical NPU TokenSpeed sees.
  For two-card runs, expose two cards (for example `0,1`).
- Do not export `CC` in this shell. The installer creates
  `$TOKENSPEED_VENV_DIR/bin/g++-cxx20` for PyTorch 2.14's C++20 headers; use
  it only inline for Triton JIT compilation or
  `test/ci_system/verify_triton_ascend.py` (for example
  `CC="$TOKENSPEED_VENV_DIR/bin/g++-cxx20" python ...`). Exporting it globally
  makes C sources in `tokenspeed-engine` / `tokenspeed-scheduler` fail to
  compile.
- Reuse the installer venv's Python for serving and environment checks (for
  example `source "$TOKENSPEED_VENV_DIR/bin/activate"`, or replace `python`
  with `"$TOKENSPEED_VENV_DIR/bin/python"`).
- Set `TOKENSPEED_CANN_ROOT` when CANN is installed outside the default
  `/usr/local/Ascend/cann-9.2.0` path.

When using `--enable-memory-saver`, the installer lock already includes
`torch-npu-memory-saver==0.1.6`; export the five memory-saver variables:

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export TORCH_HCCL_ZERO_COPY=0
export TASK_QUEUE_ENABLE=1
export ASCEND_LAUNCH_BLOCKING=0
```

Keep backend autoload enabled and leave `PYTORCH_NO_NPU_MEMORY_CACHING` unset
or `0`. The Memory Saver deployment prerequisites and policies (protocol 3,
wake order) are documented in
[Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md). The PTA
backports listed there apply only to the older CANN 9.0 / PyTorch 2.9 stack;
this CANN 9.2 / PyTorch 2.14 stack already includes those changes, so only
protocol 3, the policies, and the five environment variables above are
required.

Before starting the server, raise the locked-memory limit again in the serving
shell (the setting is per shell):

```bash
ulimit -l unlimited
```

This is required. Containers default to a max locked memory of only 64 KiB,
and Ascend pinned host buffers (Host L2/L3, KV staging) fail to allocate with
`aclrtMallocHostWithCfg 207001 / EL0018 Resource_Error_Insufficient_Host_Memory`.
Set `ulimit -l unlimited` in the same shell before launching the server. On a
shared host with tight memory, the allocation can fail transiently; confirm
`ulimit -l`, retry, or switch to an idle NPU card. For single-card local tests,
bind the server with `--host 127.0.0.1`. Two-card TP2 launches need either a
resolvable local hostname (`getent hosts $(hostname)` succeeds) or an explicit
`--dist-init-addr`; if hostname resolution fails, add a minimal hosts entry
(for example `127.0.0.1 <hostname>`) or pass `--dist-init-addr`. DP2 always
requires an explicit `--dist-init-addr` (see
[Two-NPU TP2 and DP2](#two-npu-tp2-and-dp2)).

Check the environment:

```bash
"$TOKENSPEED_VENV_DIR/bin/python" -m tokenspeed.cli env
```

The output should list the visible NPU and the dependency versions, and include
the `ulimit -l (soft)` line (the installer asserts it reports `-1`/unlimited).

## Start the server

The commands below use `python` from the installer venv; activate it first with
`source "$TOKENSPEED_VENV_DIR/bin/activate"` (or replace `python` with
`"$TOKENSPEED_VENV_DIR/bin/python"`).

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
Two-card TP2 launches need hostname resolution or an explicit
`--dist-init-addr`; DP2 always requires an explicit `--dist-init-addr`. See
[Two-NPU TP2 and DP2](#two-npu-tp2-and-dp2).

### Memory saver

Memory saver is opt-in and requires an explicit weight policy. The validated
single-card Memory Saver configuration adds:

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
example `export ASCEND_RT_VISIBLE_DEVICES=0,1`). TP2 needs either a resolvable
local hostname (`getent hosts $(hostname)` must return an address) or an
explicit `--dist-init-addr`; if hostname resolution fails, add a minimal hosts
entry (for example `127.0.0.1 <hostname>`) or pass an explicit
`--dist-init-addr`. DP2 always requires an explicit `--dist-init-addr`; a
single-node launch with `--data-parallel-size > 1` fails when it is omitted.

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
  --port 31889 \
  --dist-init-addr 127.0.0.1:29500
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

Port slots: choose a free HTTP `--port` and a free `--dist-init-addr` base port
for each running instance (the examples use `31889`). The `--dist-init-addr` port is the base of a
small control-plane port cluster (the rendezvous port plus nearby derived
ports); on a single node a busy cluster is scanned forward in steps of 10, so
give each concurrent instance its own free cluster and HTTP port. On a shared
host, set `HCCL_NPU_SOCKET_PORT_RANGE=53300-53399` (the canonical recommended
range) to keep HCCL sockets in a dedicated range.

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

## Validated scope

- Single NPU: eager serving, decode ACL Graph capture/replay, prefix cache,
  Host L2 KV store, Host L3 store (`memory` backend only), disk tier, chunked
  prefill (executes; output equivalence with unchunked prefill is unresolved;
  see Known limitations), mixed batch/overlap, retraction (triggered with
  `--debug-force-retraction-interval`; see Known limitations), memory saver
  (deployment prerequisites in
  [Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md)), grammar
  (`json_schema` only), observability, and long context (8K config validation
  only: `--max-model-len 8192 --max-total-tokens 32768
  --chunked-prefill-size 1024` with a ~2K-token prompt; the model's native
  128K/131072 context is unvalidated). Host L2 KV store, Host L3 (`memory`
  backend only), and disk tier validation covered only configuration
  acceptance, writeback/persistence, and consistent responses for
  identical-prefix requests; isolated readback after eviction or restart was
  not verified (see Known limitations).
- Two NPUs: TP2 (`--tensor-parallel-size 2 --dense-tp-size 2
  --lm-head-tp-size 2`) and DP2 attention data parallelism
  (`--data-parallel-size 2 --attn-tp-size 1` with explicit
  `--dist-init-addr`). Larger parallel sizes are unverified.
- Sampling: greedy and `ascend_full` probability sampling. `ascend_full`
  non-greedy sampling was exercised only through the portable Torch fallback
  (parameter filtering for temperature/top-k/top-p/min-p, seed reproducibility,
  and seed-dependent outputs). The native `flash_ops` sampling path is not
  supported: it requires the external `flash_ops` package (which provides the
  six `torch.ops.custom` sampling operators), and that package is not included
  or provided in this validated environment. Only the portable Torch fallback
  is supported and validated. The portable fallback runs automatically
  whenever `flash_ops` is missing (the sampler logs a `flash_ops is
  unavailable; using the portable Torch sampling fallbacks` warning; there is
  no configuration switch to disable the fallback or force the native path).
  Its top-k and top-p truncate by sorted position,
  whereas the reference/native semantics keep every token tied with the
  boundary value; for exact cumulative top-p boundaries without ties the
  fallback matches the reference rule (`cumulative-before < top_p`). Ties are
  therefore a known difference (see the known limitations below). Sampling
  validation covers only regular distributions without ties. The default
  command above uses greedy.
- Config/library gates (configuration parsing and fail-closed checks only, not
  functional availability): Shared L2 config contract, full-vocabulary binary
  top-k (fails closed on Llama-3.2-1B because vocab size 128256 is not
  divisible by the blockwise width 32768), and `--numerics rl-bitwise` (fails
  closed on Llama-3.2). None of these gates claims feature support on this
  path.
- Not supported/validated: pipeline parallelism, Shared L2 data path (gate
  check only), peer prefix, PD/EPD disaggregation, weight/KV-cache
  quantization, prefill ACL Graph, online weight update execution (see below),
  and performance/accuracy guarantees beyond the partial validation described
  below.
- Accuracy: the basic 2-prompt greedy smoke passed (top-1 32/32
  and 8/8; max abs logprob diff 0.038 and 0.028; mean 0.0046 and 0.0036).
  Extended validation captured 41 requests against 35 HuggingFace BF16
  evaluations: 25 passed / 10 exceeded thresholds (greedy 16/23, sampling
  9/12; graph decode 3/3 and DP2 3/3 matched eager; TP2 3/4 with outputs
  matching eager but multiturn logprob max 0.0895 vs HF and 0.1023 vs eager,
  above the 0.05 threshold). There is no NVIDIA GPU baseline; accuracy is
  therefore partially validated and does not claim a full pass. The residual
  over-threshold items and the chunked-vs-unchunked divergence remain known
  limitations of this validated path.

## Supported scope and known limitations

- The validated Llama-3.2 path runs unquantized BF16 original weights (leave
  `--quantization` unset) with `--dtype bfloat16` or `auto` and a BF16 KV cache
  (`--kv-cache-dtype auto` or `bfloat16`); on Ascend A2, Llama-3.2 NPU startup
  validation rejects other dtypes, quantization formats, and other KV-cache
  precisions. Other NPU models keep their existing quantization behavior (for
  example, the GPT-OSS recipe still uses `--quantization mxfp4`).
- For Llama-3.2, `--load-format runai_streamer` is rejected on Ascend A2. The
  CLI accepts `auto`, `safetensors`, `pt`, `runai_streamer`, `npcache`, `dummy`,
  and `extensible`; the Llama-3.2 A2 startup validation rejects only
  `runai_streamer`. This guide only exercises `auto`, so the other non-rejected
  formats are unvalidated on NPU.
- `--gpu-memory-utilization` defaults to `0.95` on NPU and is expressed as a
  fraction of the device HBM. `--kv-cache-quant-method` must stay `none`.
  `--base-gpu-id` and `--gpu-id-step` address logical NPU ordinals exposed by
  `ASCEND_RT_VISIBLE_DEVICES`. Pure parameter-value checks (`--base-gpu-id` is
  non-negative and `--gpu-id-step` is positive) run during `ServerArgs`
  construction; the range check that every local rank ordinal
  (`base_gpu_id + (local_ranks - 1) * gpu_id_step`) stays below the visible
  device count runs before server launch (launch time), when
  `ASCEND_RT_VISIBLE_DEVICES` visibility is known.
- Peer prefix sharing (`--peer-prefix-*`) and PD/EPD disaggregation
  (`--disaggregation-mode`) depend on an Ascend-compatible
  `tokenspeed-mooncake` transport engine; the validated lock does not include a
  `tokenspeed-mooncake` build and these paths are not supported or validated in
  the current environment.
- Host L2 KV store, Host L3 (`memory` backend only), and disk tier validation
  covered only configuration acceptance, writeback/persistence, and consistent
  responses for identical-prefix requests; isolated readback after eviction or
  restart was not verified, so these results do not establish cache-tier
  readback. Asynchronous L3 storage is validated only with the in-process
  `memory` backend; the Mooncake L3 backend is not installed and is unsupported
  on this path.
- Retraction was exercised with `--debug-force-retraction-interval` to force
  triggering rather than naturally through capacity limits.
- Chunked prefill executes and completes requests, but output
  equivalence is not met in the extended 2079-token check: chunked-prefill-size
  1024 vs 4096 diverges at output token 11 (pre-divergence max abs logprob
  diff 0.103). Repeated chunked requests are deterministic; repeated unchunked
  requests keep the same output tokens but logprobs differ by max 0.069.
- ACL Graph capture is validated for decode only; prefill ACL Graph
  capture/replay is unvalidated and the guide keeps `--disable-prefill-graph`.
- The NPU data path for a Shared L2 pool is not implemented or validated. Only
  the `--shared-l2-config` configuration contract and conflict rejection are
  checked; do not assume Shared L2 pool support on this path.
- Full-vocabulary binary top-k (`--full-vocab-top-k`) and `--numerics
  rl-bitwise` are config/library gate checks only. On Llama-3.2-1B-Instruct
  both fail closed: vocab size 128256 is not divisible by the blockwise logprob
  block width (32768), and Llama-3.2 is not in the verified `rl-bitwise` model
  list. Neither check demonstrates functional availability on this model.
- Online weight update (`--model-update-config` / `--model-update-sdk-module` /
  `--model-update-engine-type` / `--model-update-draft-weights`): only
  the configuration contract and lazy SDK import are validated; an
  actual `update_weights_from_mooncake` requires an external Model Updater SDK
  and Mooncake weight store, which is not exercised here.
- Reasoning/tool-call parsing: the default command's
  `--reasoning-parser passthrough` argument is accepted; `--tool-call-parser`
  is not validated on this path.
- Grammar-constrained decoding is validated only with `json_schema`;
  `regex`, `ebnf`, and `structural_tag` are unvalidated.
- Long context is validated only at the 8K configuration level
  (`--max-model-len 8192`, ~2K-token prompt); the model's native 128K/131072
  context is unvalidated. A 499-token prompt passed the HF reference check
  (max logprob diff 0.0103); the 2079-token chunked/unchunked divergence and
  repeat-request logprob non-determinism are listed above.
- Memory saver deployment prerequisites (`torch-npu-memory-saver==0.1.6`, the
  five environment variables, protocol 3, and policies) are documented in
  [Ascend ACL Graph Memory Saver](../serving/ascend-memory-saver.md). The PTA
  backports listed there apply only to the older CANN 9.0 / PyTorch 2.9 stack;
  this CANN 9.2 / PyTorch 2.14 stack already includes those changes, so only
  protocol 3, the policies, and the five environment variables are required.
- Pipeline parallelism (`--pipeline-parallel-size > 1`) is not supported or
  validated on NPU for this runbook. The runtime only enables pipeline
  parallelism for the `prefill` role, which requires PD/Mooncake.
- Probability sampling: `ascend_full` non-greedy sampling is validated
  only through the portable Torch fallback (graph-safe, slower). The native
  `flash_ops` path is not supported in this validated environment because the
  external `flash_ops` package is not included or provided; only the portable
  Torch fallback is supported and validated. The fallback runs automatically
  whenever `flash_ops` is missing (a warning is logged; there is no switch to
  disable the fallback or force the native path). Its top-k and top-p truncate
  by sorted position, whereas the reference/native semantics keep every token
  tied with the boundary value; for exact cumulative top-p boundaries without
  ties the fallback matches the reference rule (`cumulative-before < top_p`).
  Tied logits are therefore a known difference and cannot be claimed
  equivalent. Sampling validation covers only regular distributions without
  ties. The default command uses greedy decoding (`--sampling-backend greedy`).
- Dense TP independent parallelism (`--dense-tp-size` different from
  `--attn-tp-size`) is unverified; the validated TP2 run uses attention TP,
  dense TP, and LM-head TP all at 2.
- Observability validation covers `/metrics`, request statistics, and the
  profiler module only; OTLP traces and `--kv-events-config` are not validated.
- Overlap scheduling covers the default configuration value and normal serving
  output; behavior with `--disable-overlap-schedule` was not separately
  compared.
- Only Llama-3.2-1B-Instruct on Ascend 910B3 / A2 is validated; other model
  sizes (including Llama-3.2 3B/11B/Vision) and non-A2 generations are
  unverified. Performance is only observed
  descriptively (no benchmark), and accuracy is partially validated (basic
  2-prompt smoke passed; extended 25/35 passed with 10 over-threshold items and
  no GPU baseline).
- Llama-3.2 startup validation runs only on Ascend A2. On non-A2 generations
  (A3, A5, or unknown), the A2-only startup validation is skipped with a
  one-time warning, and those generations remain unvalidated. Model
  identification checks the checkpoint basename and, for local checkpoint
  directories, `config.json` with `model_type: llama`, architecture
  `LlamaForCausalLM`, `vocab_size: 128256`, tied word embeddings, and a
  Llama-3.2 text-model shape (`hidden_size`/`num_hidden_layers` 2048/16 or
  3072/28); other Llama-2/3/3.1 checkpoints are not treated as Llama-3.2. A
  renamed remote model ID without a readable local checkpoint config is a
  known limitation.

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
- **Two-card TP2 startup cannot resolve the hostname or rendezvous.** Run
  `getent hosts $(hostname)`. If it does not resolve for TP2, add a minimal
  hosts entry (for example `127.0.0.1 <hostname>`) or pass an explicit
  `--dist-init-addr 127.0.0.1:<free-port>`; DP2 always requires an explicit
  `--dist-init-addr`. For single-card local tests, use `--host 127.0.0.1`.
- **Installation times out or needs offline packages.** Raise
  `TOKENSPEED_PIP_TIMEOUT` (default 600 seconds), set
  `TOKENSPEED_WHEELHOUSE=/path/to/wheels` (the installer then forces pip
  offline with `--no-index` and `--find-links`; the directory must contain all
  required wheels), and rerun
  `tokenspeed-kernel-npu/scripts/install_ascend_env.sh` with a fresh
  `TOKENSPEED_VENV_DIR` (delete the previous path first).
- **`ModuleNotFoundError: No module named 'tokenspeed_engine._native'` or
  `ImportError: cannot import name 'SharedL2Config'`.** The environment is
  missing the locally built `tokenspeed-engine` artifacts or is using the PyPI
  wheel. Rebuild with
  `"$TOKENSPEED_VENV_DIR/bin/python" -m pip install --no-build-isolation --no-deps -e ./tokenspeed-engine`
  or delete `$TOKENSPEED_VENV_DIR` and rerun
  `tokenspeed-kernel-npu/scripts/install_ascend_env.sh` with
  `TOKENSPEED_CANN_ROOT=/usr/local/Ascend/cann-9.2.0`.
- **Triton compilation fails with `#error C++20 or later compatible compiler is
  required to use ATen`.** Prefix the Triton JIT compilation or
  `test/ci_system/verify_triton_ascend.py` command with
  `CC="$TOKENSPEED_VENV_DIR/bin/g++-cxx20"` inline; do not export it during
  installation or engine/scheduler builds.
- **No NPU in `python -m tokenspeed.cli env`.** Confirm CANN is sourced
  (`source /usr/local/Ascend/cann-9.2.0/set_env.sh`),
  `ASCEND_RT_VISIBLE_DEVICES` is set, and `torch_npu` is installed in the
  active venv.
