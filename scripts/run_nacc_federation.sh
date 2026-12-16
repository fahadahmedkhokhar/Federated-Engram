#!/usr/bin/env bash
# Train and evaluate the NACC multi-disease federation (one client per research center)
# for each prepared feature set. Usage:
#   scripts/run_nacc_federation.sh NACC/prepared reports/nacc/federated nacc-v1 [feature sets...]
set -euo pipefail

source_dir="$(realpath "${1:?Pass the prepared NACC output directory}")"
output_dir="${2:?Pass a new report directory}"
run_prefix="${3:?Pass a fresh run prefix beginning with nacc-}"
shift 3
feature_sets=("${@:-full without_cognitive background}")
read -r -a feature_sets <<< "${feature_sets[*]}"
if [[ "$run_prefix" != nacc-* || ! "$run_prefix" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid NACC run prefix" >&2
  exit 1
fi
rounds="${ROUNDS:-5}"

export HF_HUB_OFFLINE=1 ENGRAM_DEVICE=cuda OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$output_dir/logs"

read -r clients max_examples < <(python - "$source_dir" <<'EOF'
import json, sys
summary = json.load(open(f"{sys.argv[1]}/reports/summary.json"))
clients = len(summary["clients"])
# Round the bound up; SecAgg+ needs clients * max_examples < 2**20 with the default row clip.
bound = -(-summary["max_train_visits_per_client"] // 1000) * 1000
if clients * bound >= 2**20:
    sys.exit("Cohort too large for the SecAgg+ quantization bound; raise min-participants")
print(clients, bound)
EOF
)
echo "Federation: $clients clients, max-examples=$max_examples, rounds=$rounds"

for features in "${feature_sets[@]}"; do
  tag="$run_prefix-$features"
  export ENGRAM_DATA_DIR="$source_dir/datasets/$features"
  flwr run . nacc-gpu --stream \
    --federation-config "options.num-supernodes=$clients options.backend.client-resources.num-cpus=2 options.backend.client-resources.num-gpus=${GPUS_PER_CLIENT:-0.5}" \
    --run-config "dataset-kind=\"nacc\" run-name=\"$tag\" rounds=$rounds min-available=$clients min-fit=$clients fraction-fit=1.0 batch-size=32 max-examples=$max_examples model-profile=\"${MODEL_PROFILE:-homogeneous}\" aggregation=\"${AGGREGATION:-fedavg}\" server-lr=${SERVER_LR:-0.01}" 2>&1 |
    tee "$output_dir/logs/$tag.log"
  python -m federated_engram.nacc.evaluate --source "$source_dir" --features "$features" \
    --run "$tag" --out "$output_dir" --rounds "$rounds" 2>&1 |
    tee "$output_dir/logs/$tag.evaluation.log"
done
