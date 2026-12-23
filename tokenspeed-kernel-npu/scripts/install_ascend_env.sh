#!/usr/bin/env bash
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

TOKENSPEED_CANN_ROOT="${TOKENSPEED_CANN_ROOT:-/usr/local/Ascend/cann-9.2.0}"
TOKENSPEED_VENV_DIR="${TOKENSPEED_VENV_DIR:-/tmp/tokenspeed-ascend-venv}"
TOKENSPEED_PYTHON_BIN="${TOKENSPEED_PYTHON_BIN:-python3}"
TOKENSPEED_PIP_TIMEOUT="${TOKENSPEED_PIP_TIMEOUT:-600}"
TOKENSPEED_PIP_INDEX_URL="${TOKENSPEED_PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
TOKENSPEED_ASCEND_PYPI="${TOKENSPEED_ASCEND_PYPI:-https://mirrors.huaweicloud.com/ascend/repos/pypi}"
TOKENSPEED_PYTORCH_CPU_INDEX_URL="${TOKENSPEED_PYTORCH_CPU_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
TOKENSPEED_WHEELHOUSE="${TOKENSPEED_WHEELHOUSE:-}"
export TOKENSPEED_CANN_ROOT
export TOKENSPEED_KERNEL_BACKEND="${TOKENSPEED_KERNEL_BACKEND:-npu}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"

LOCKED_MEMORY_LIMIT="$(ulimit -l)"
if [[ "${LOCKED_MEMORY_LIMIT}" != "unlimited" ]]; then
    echo "Locked-memory limit is too low: ulimit -l reports '${LOCKED_MEMORY_LIMIT}'." >&2
    echo "Run 'ulimit -l unlimited' in this shell before installing, or raise the container RLIMIT_MEMLOCK limit." >&2
    exit 1
fi

if [[ -e "${TOKENSPEED_VENV_DIR}" ]]; then
    echo "Refusing to reuse existing venv: ${TOKENSPEED_VENV_DIR}" >&2
    echo "Remove it first, or set TOKENSPEED_VENV_DIR to a fresh path." >&2
    exit 1
fi

VENV_CREATED=0
cleanup_venv() {
    local status=$?
    trap - EXIT
    if [[ "${status}" -ne 0 && "${VENV_CREATED}" -eq 1 ]]; then
        echo "Install failed; removing incomplete venv: ${TOKENSPEED_VENV_DIR}" >&2
        rm -rf "${TOKENSPEED_VENV_DIR}"
    fi
    exit "${status}"
}
trap cleanup_venv EXIT

if [[ ! -r "${TOKENSPEED_CANN_ROOT}/set_env.sh" ]]; then
    echo "CANN environment script not found: ${TOKENSPEED_CANN_ROOT}/set_env.sh" >&2
    exit 1
fi

# shellcheck disable=SC1091
set +u
source "${TOKENSPEED_CANN_ROOT}/set_env.sh"
set -u

VENV_CREATED=1
"${TOKENSPEED_PYTHON_BIN}" -m venv "${TOKENSPEED_VENV_DIR}"
VENV_DIR="${TOKENSPEED_VENV_DIR}"
VENV_PYTHON="${VENV_DIR}/bin/python"

# Triton-Ascend compiles its launcher stub with -std=c++17/-std=gnu++17, while
# PyTorch 2.14 ATen headers require C++20. Generate a wrapper for Triton only; do
# not export CC globally because C sources in engine/scheduler builds need the
# default compiler.
REAL_CXX="$(command -v "${CXX:-g++}" || true)"
if [[ -z "${REAL_CXX}" ]]; then
    echo "C++ compiler not found (tried CXX=${CXX:-unset} and g++ in PATH)" >&2
    exit 1
fi
CC_WRAPPER="${VENV_DIR}/bin/g++-cxx20"
cat > "${CC_WRAPPER}" <<WRAPPER
#!/usr/bin/env bash
set -e
args=()
for arg in "\$@"; do
    case "\${arg}" in
        -std=c++17) args+=("-std=c++20") ;;
        -std=gnu++17) args+=("-std=gnu++20") ;;
        *) args+=("\${arg}") ;;
    esac
done
exec "${REAL_CXX}" "\${args[@]}"
WRAPPER
chmod +x "${CC_WRAPPER}"

if [[ -n "${TOKENSPEED_WHEELHOUSE}" ]]; then
    export PIP_NO_INDEX=1
    export PIP_FIND_LINKS="${TOKENSPEED_WHEELHOUSE}"
    PIP_ARGS=(
        --timeout "${TOKENSPEED_PIP_TIMEOUT}"
        --no-index
        --find-links "${TOKENSPEED_WHEELHOUSE}"
        --no-compile
    )
else
    # Export the mirror configuration so nested pip invocations (for example
    # build-requirement installs run from setup.py) inherit the same indexes.
    export PIP_TIMEOUT="${TOKENSPEED_PIP_TIMEOUT}"
    export PIP_INDEX_URL="${TOKENSPEED_PIP_INDEX_URL}"
    export PIP_EXTRA_INDEX_URL="${TOKENSPEED_ASCEND_PYPI} ${TOKENSPEED_PYTORCH_CPU_INDEX_URL}"
    PIP_ARGS=(
        --timeout "${TOKENSPEED_PIP_TIMEOUT}"
        --index-url "${TOKENSPEED_PIP_INDEX_URL}"
        --extra-index-url "${TOKENSPEED_ASCEND_PYPI}"
        --extra-index-url "${TOKENSPEED_PYTORCH_CPU_INDEX_URL}"
        --no-compile
    )
fi

BUILD_TOOLS_LOCK="${SCRIPT_DIR}/ascend-build-tools.lock"
if [[ ! -r "${BUILD_TOOLS_LOCK}" ]]; then
    echo "Build-tool lock not found: ${BUILD_TOOLS_LOCK}" >&2
    exit 1
fi

if [[ -n "${TOKENSPEED_WHEELHOUSE}" ]]; then
    "${VENV_PYTHON}" -m pip install \
        --no-index \
        --find-links "${TOKENSPEED_WHEELHOUSE}" \
        --require-hashes \
        --no-deps \
        --only-binary=:all: \
        -r "${BUILD_TOOLS_LOCK}"
else
    "${VENV_PYTHON}" -m pip install \
        "${PIP_ARGS[@]}" \
        --require-hashes \
        --no-deps \
        --only-binary=:all: \
        -r "${BUILD_TOOLS_LOCK}"
fi

LOCK_FILE="${SCRIPT_DIR}/ascend-requirements.lock"
if [[ ! -r "${LOCK_FILE}" ]]; then
    echo "Dependency lock not found: ${LOCK_FILE}" >&2
    exit 1
fi

# The lock pins the validated PyPI set (pytest 8.3.2, no pytest>=9, no
# torchvision, no CANN file:// wheels). --no-deps keeps the editable package
# metadata from dragging in pytest>=9 or torchvision. triton_ascend is
# installed separately after the rest of the lock so its files overwrite
# triton==3.5.0 instead of being unpacked in the same pip transaction.
LOCAL_LOCK="${VENV_DIR}/local.lock"
REMOTE_LOCK="${VENV_DIR}/remote.lock"
TRITON_ASCEND_LOCK="${VENV_DIR}/triton-ascend.lock"
TRITON_ASCEND_LOCAL="$("${VENV_PYTHON}" - "${LOCK_FILE}" "${TOKENSPEED_WHEELHOUSE}" "${LOCAL_LOCK}" "${REMOTE_LOCK}" "${TRITON_ASCEND_LOCK}" <<'PY'
import re
import sys
from pathlib import Path

lock_path, wheelhouse, local_path, remote_path, triton_path = sys.argv[1:6]


def norm(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


triton_ascend_key = (norm("triton_ascend"), norm("3.2.1"))
wheel_keys = set()
if wheelhouse:
    for entry in Path(wheelhouse).iterdir():
        if not entry.is_file() or entry.suffix != ".whl":
            continue
        parts = entry.name[:-4].split("-")
        if len(parts) >= 5:
            wheel_keys.add((norm(parts[0]), norm(parts[1])))

local_lines = []
remote_lines = []
triton_line = None
for raw in Path(lock_path).read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    requirement = re.split(r"\s+--hash=", line, maxsplit=1)[0].strip()
    name, sep, version = requirement.partition("==")
    key = (norm(name), norm(version)) if sep else None
    if key == triton_ascend_key:
        triton_line = line
        continue
    if key is not None and key in wheel_keys:
        local_lines.append(line)
    else:
        remote_lines.append(line)

if triton_line is None:
    raise SystemExit("triton-ascend entry not found in dependency lock")

Path(local_path).write_text(
    "".join(f"{line}\n" for line in local_lines), encoding="utf-8"
)
Path(remote_path).write_text(
    "".join(f"{line}\n" for line in remote_lines), encoding="utf-8"
)
Path(triton_path).write_text(triton_line + "\n", encoding="utf-8")
print("1" if triton_ascend_key in wheel_keys else "0")
PY
)"

if [[ -s "${LOCAL_LOCK}" ]]; then
    "${VENV_PYTHON}" -m pip install \
        --no-deps \
        --no-index \
        --find-links "${TOKENSPEED_WHEELHOUSE}" \
        --require-hashes \
        --no-build-isolation \
        -r "${LOCAL_LOCK}"
fi
if [[ -s "${REMOTE_LOCK}" ]]; then
    "${VENV_PYTHON}" -m pip install \
        "${PIP_ARGS[@]}" \
        --no-deps \
        --require-hashes \
        --no-build-isolation \
        -r "${REMOTE_LOCK}"
fi

# Install Triton-Ascend last so its patched triton/_C/libtriton.so overwrites
# the one from triton==3.5.0.
if [[ "${TRITON_ASCEND_LOCAL}" == "1" ]]; then
    "${VENV_PYTHON}" -m pip install \
        --no-deps \
        --no-index \
        --find-links "${TOKENSPEED_WHEELHOUSE}" \
        --require-hashes \
        --no-build-isolation \
        -r "${TRITON_ASCEND_LOCK}"
else
    "${VENV_PYTHON}" -m pip install \
        "${PIP_ARGS[@]}" \
        --no-deps \
        --require-hashes \
        --no-build-isolation \
        -r "${TRITON_ASCEND_LOCK}"
fi

# Rebuild the local native extensions from source.
unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS RUSTFLAGS
unset CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_PREFIX_PATH
rm -rf "${REPO_ROOT}/tokenspeed-engine/target"
rm -f "${REPO_ROOT}/tokenspeed-engine/python/tokenspeed_engine/_native"*.so
rm -f "${REPO_ROOT}/tokenspeed-engine/python/tokenspeed_engine/_host"*.so
rm -f "${REPO_ROOT}/tokenspeed-engine/python/tokenspeed_engine/bin/ts-host"
rm -rf "${REPO_ROOT}/tokenspeed-scheduler/build"

for pkg_dir in \
    "${REPO_ROOT}/tokenspeed-kernel-npu" \
    "${REPO_ROOT}/tokenspeed-scheduler" \
    "${REPO_ROOT}/tokenspeed-engine" \
    "${REPO_ROOT}/tokenspeed-kernel/python" \
    "${REPO_ROOT}/python"; do
    if [[ ! -d "${pkg_dir}" ]]; then
        echo "Missing in-repo package directory: ${pkg_dir}" >&2
        exit 1
    fi
    "${VENV_PYTHON}" -m pip install \
        "${PIP_ARGS[@]}" \
        --no-build-isolation \
        --no-deps \
        -e "${pkg_dir}"
done

# Fail the install when any pinned lock entry is missing or resolves to a
# different version. Editable local packages rebuilt from this checkout keep
# working-tree metadata and are exempt from the pin check.
"${VENV_PYTHON}" - "${LOCK_FILE}" "${BUILD_TOOLS_LOCK}" <<'PY'
import importlib.metadata as metadata
import json
import re
import sys
from pathlib import Path

lock_paths = sys.argv[1:]
failures = []
verified = 0
seen_versions = {}


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_editable(dist) -> bool:
    direct_url = dist.read_text("direct_url.json")
    if not direct_url:
        return False
    try:
        info = json.loads(direct_url)
    except ValueError:
        return False
    return bool(info.get("dir_info", {}).get("editable"))


for lock_path in lock_paths:
    file_verified = 0
    for raw in Path(lock_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        requirement = re.split(r"\s+--hash=", line, maxsplit=1)[0].strip()
        name, sep, expected = requirement.partition("==")
        if not sep:
            failures.append(f"unparsable lock entry in {lock_path}: {raw!r}")
            continue
        name = name.strip()
        expected = expected.strip()
        key = norm(name)
        if key in seen_versions:
            if seen_versions[key] != expected:
                failures.append(
                    f"{name}: conflicting versions {seen_versions[key]} and "
                    f"{expected} across lock files"
                )
            continue
        seen_versions[key] = expected
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            failures.append(f"missing {name}=={expected}")
            continue
        if is_editable(dist):
            continue
        if dist.version != expected:
            failures.append(f"{name}: expected {expected}, installed {dist.version}")
            continue
        verified += 1
        file_verified += 1
    print(f"Verified {file_verified} pinned dependencies from {lock_path}")

if failures:
    print("Lock verification failed:", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    sys.exit(1)

print(
    f"Verified {verified} pinned dependencies total across "
    f"{len(lock_paths)} lock files"
)
PY

export PYTHONPATH="${REPO_ROOT}/python:${REPO_ROOT}/tokenspeed-kernel/python:${REPO_ROOT}/tokenspeed-kernel-npu/python:${PYTHONPATH:-}"
export TOKENSPEED_CANN_ROOT
export TOKENSPEED_KERNEL_BACKEND

"${VENV_PYTHON}" -c "import tokenspeed, tokenspeed_kernel, tokenspeed_kernel_npu, tokenspeed_engine"
"${VENV_PYTHON}" -c "import importlib.metadata as m; assert m.version('tokenspeed-scheduler') == '0.1.58', m.version('tokenspeed-scheduler')"

ENGINE_PKG="${REPO_ROOT}/tokenspeed-engine/python/tokenspeed_engine"
if ! compgen -G "${ENGINE_PKG}/_native*.so" >/dev/null; then
    echo "Missing tokenspeed-engine native artifact: ${ENGINE_PKG}/_native*.so" >&2
    exit 1
fi
if ! compgen -G "${ENGINE_PKG}/_host*.so" >/dev/null; then
    echo "Missing tokenspeed-engine host artifact: ${ENGINE_PKG}/_host*.so" >&2
    exit 1
fi
if [[ ! -e "${ENGINE_PKG}/bin/ts-host" ]]; then
    echo "Missing tokenspeed-engine host binary: ${ENGINE_PKG}/bin/ts-host" >&2
    exit 1
fi

ENV_OUTPUT="$("${VENV_PYTHON}" -m tokenspeed.cli env)"
printf '%s\n' "${ENV_OUTPUT}"
MEMLOCK_SOFT=""
while IFS= read -r env_line; do
    if [[ "${env_line}" == "ulimit -l (soft): "* ]]; then
        MEMLOCK_SOFT="${env_line#ulimit -l (soft): }"
    fi
done <<< "${ENV_OUTPUT}"
if [[ "${MEMLOCK_SOFT}" != "-1" && "${MEMLOCK_SOFT}" != "unlimited" ]]; then
    echo "tokenspeed.cli env reported ulimit -l (soft)='${MEMLOCK_SOFT}'; expected -1 (RLIM_INFINITY) or unlimited." >&2
    echo "Run 'ulimit -l unlimited' in this shell, or raise the container RLIMIT_MEMLOCK limit, and rerun." >&2
    exit 1
fi
CC="${CC_WRAPPER}" "${VENV_PYTHON}" "${REPO_ROOT}/test/ci_system/verify_triton_ascend.py"

echo "Venv path: ${VENV_DIR}"
echo "C++20 compiler wrapper (use inline CC=... only for Triton JIT/verify; do not export globally): ${CC_WRAPPER}"
echo "Ascend environment ready"
