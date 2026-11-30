#!/usr/bin/env bash
set -euo pipefail

source_dir="$(realpath "${1:?Pass the prepared ADNI output directory}")"
output_dir="${2:?Pass a new report directory}"
run_prefix="${3:?Pass a fresh run prefix beginning with adni-}"
if [[ "$run_prefix" != adni-* || ! "$run_prefix" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid ADNI run prefix" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1 ENGRAM_DEVICE=cuda OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$output_dir/logs"

for alpha in 0.1 0.5 1.0; do
  for features in full without_cognitive; do
    tag="$run_prefix-${alpha//./p}-$features"
    export ENGRAM_DATA_DIR="$source_dir/datasets/alpha_$alpha/$features"
    flwr run . adni-gpu --stream --run-config "dataset-kind=\"adni\" run-name=\"$tag\" rounds=5 min-available=3 min-fit=3 fraction-fit=1.0 batch-size=32 max-examples=5000" 2>&1 |
      tee "$output_dir/logs/$tag.log"
    python -m federated_engram.adni.evaluate --source "$source_dir" --alpha "$alpha" \
      --features "$features" --run "$tag" --out "$output_dir" --rounds 5 2>&1 |
      tee "$output_dir/logs/$tag.evaluation.log"
  done
done

python -m federated_engram.adni.paper "$output_dir"
