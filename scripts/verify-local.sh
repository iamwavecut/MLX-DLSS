#!/usr/bin/env bash
# Local verification with the external weights CI cannot see: release build with
# testing enabled, every Swift suite (external-weight cases run when
# MLXDLSS_LOGICAL_WEIGHTS points at the logical safetensors), the public-tree
# audit and the Python package tests. Run before pushing kernel or pipeline changes.
# Without MLXDLSS_LOGICAL_WEIGHTS the suites run once per network found in
# weights/: the small network (the 310.9.16 default) first, then HT.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
weights=()
if [[ -n "${MLXDLSS_LOGICAL_WEIGHTS:-}" ]]; then
  weights=("$MLXDLSS_LOGICAL_WEIGHTS")
else
  for suffix in "-Small" ""; do
    name="dlssnr-weights-logical"
    [[ -z "$suffix" ]] || name="dlssnr-small-weights-logical"
    file="$project_root/weights/$name.safetensors"
    [[ -f "$file" ]] || file="$project_root/weights/NeuralRendering$suffix.dlssmodel/weights.safetensors"
    if [[ -f "$file" ]]; then weights+=("$file"); fi
  done
fi
swift build -c release --build-tests -Xswiftc -enable-testing
bin_path="$(swift build -c release --show-bin-path)"
# Always refresh: a colocated library from another MLX version would shadow the build's own.
MLXDLSS_PREPARE_SKIP_SWIFT_BUILD=1 MLXDLSS_BUILD_CONFIGURATION=release \
  scripts/prepare-mlx-metallib.sh
if [[ ${#weights[@]} -eq 0 ]]; then
  echo "external weights: not found, external-weight cases will skip" >&2
  swift test -c release -Xswiftc -enable-testing --skip-build
else
  for file in "${weights[@]}"; do
    echo "external weights: $file"
    MLXDLSS_LOGICAL_WEIGHTS="$file" swift test -c release -Xswiftc -enable-testing --skip-build
  done
fi
scripts/audit-public-tree.sh .
python="${MLXDLSS_PYTHON:-}"
if [[ -z "$python" && -x "$project_root/.venv/bin/python" ]]; then python="$project_root/.venv/bin/python"; fi
if [[ -n "$python" ]]; then
  export MLXDLSS_BINARY="$bin_path/mlxdlss"
  if [[ -z "${MLXDLSS_LOGICAL_WEIGHTS:-}" ]]; then
    for package in "$project_root"/weights/NeuralRendering{,-Small}.dlssmodel; do
      if [[ -f "$package/weights.safetensors" ]]; then
        MLXDLSS_LOGICAL_WEIGHTS="$package/weights.safetensors" MLXDLSS_NEURAL_RENDERING_PACKAGE="$package" \
          "$python" -m unittest Tests.ToolsTests.test_neural_rendering_reference.NeuralRenderingReferenceTests.test_external_full_model_matches_mlx_head
      fi
    done
  fi
  (cd python && "$python" -m unittest discover -s tests -t . -p 'test_*.py')
else
  echo "python tests: skipped (set MLXDLSS_PYTHON or create .venv)" >&2
fi
echo "verify-local: passed"
