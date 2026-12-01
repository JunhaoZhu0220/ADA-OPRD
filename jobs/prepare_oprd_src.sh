OPRD_JOBS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

check_upstream() {
  local rev sha
  rev=$(cat "$UPSTREAM/UPSTREAM_COMMIT") || return 1
  case "$rev" in
    "$OPRD_COMMIT"*) ;;
    *) echo "$UPSTREAM is at $rev, not $OPRD_COMMIT" >&2; return 1 ;;
  esac
  if command -v sha256sum >/dev/null; then sha=(sha256sum); else sha=(shasum -a 256); fi
  (cd "$UPSTREAM" && "${sha[@]}" -c --quiet MANIFEST.sha256) \
    || { echo "$UPSTREAM differs from its MANIFEST.sha256" >&2; return 1; }
  echo "OPRD ${rev:0:7} from $UPSTREAM, MANIFEST.sha256 verified"
}

prepare_oprd_src() {
  local src=${1:?prepare_oprd_src <dir>}
  check_upstream || return 1
  mkdir -p "$src"
  rsync -a --delete "$UPSTREAM/verl/" "$src/verl/"
  cp "$UPSTREAM/rep_distillation.sh" "$UPSTREAM/on_policy_distillation.sh" "$src/"
  ln -sfn "$UPSTREAM/datasets" "$src/datasets"
  python "$ADA_ROOT/layer_weighting/apply_patch.py" "$src" "$OPRD_JOBS_DIR/private_ray.sh" || return 1
  echo "differences from upstream OPRD:"
  diff -r -x __pycache__ "$UPSTREAM/verl" "$src/verl" || true
  diff "$UPSTREAM/on_policy_distillation.sh" "$src/on_policy_distillation.sh" || true
}

check_oprd_src() {
  python -B -m unittest discover -q -s "$ADA_ROOT/tests" -p 'test_weight_rules.py' \
    || { echo 'check_oprd_src: weight rule tests failed' >&2; return 1; }
  (cd "$1/verl" && PYTHONPATH=$PWD TOKENIZER_DIR=$2 python "$ADA_ROOT/layer_weighting/check.py")
}
