#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [ $# -lt 2 ]; then
  cat <<'USAGE'
usage: bash submit.sh <pair> <method>... [-- <sbatch options>]

  <pair>    deepseek, llama3b or qwen3_4b
  <method>  baselines, or one of METHODS in methods.sh

DATA_SEED=N shuffles the training set with seed N and appends -seed<N> to the run name.
DRY_RUN=1 prints the commands.
USAGE
  exit 2
fi
pair=$1
shift
methods=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do methods+=("$1"); shift; done
[ $# -eq 0 ] || shift
[ -f "pairs/$pair.sh" ] && [ "$pair" != large_pair ] || { echo "unknown pair $pair" >&2; exit 2; }

[ "${DRY_RUN:-0}" = 1 ] || mkdir -p ../logs
for method in "${methods[@]}"; do
  name=$(
    set -e
    SEED_SUFFIX=${DATA_SEED:+-seed$DATA_SEED}
    source ./env.sh
    source "pairs/$pair.sh"
    source ./methods.sh
    if [ "$method" != baselines ]; then set_method "$method"; fi
    run_name "$method"
  )
  submit=(env PAIR="$pair" METHOD="$method" sbatch --export=ALL --job-name="$name" "$@" train.slurm)
  if [ "$method" = baselines ]; then
    submit=(env PAIR="$pair" METHOD=uniform BASELINES_ONLY=1 sbatch --export=ALL --job-name="$name" "$@" train.slurm)
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "${submit[*]}"; else "${submit[@]}"; fi
done
