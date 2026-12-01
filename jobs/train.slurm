#!/bin/bash
#SBATCH --job-name=ada-oprd
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=48:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
source jobs/env.sh
RUN_NAME=${RUN_NAME:-$SLURM_JOB_NAME}
if [ -z "${EVAL_CKPT_STEP:-}" ] && [ "${BASELINES_ONLY:-0}" != 1 ] && [ -f "$OUT_DIR/$RUN_NAME/.training_finished" ]; then
  echo "$RUN_NAME has finished training already"
  exit 0
fi
PAIR=${PAIR:-deepseek}
source "jobs/pairs/$PAIR.sh"
if [ -n "${METHOD:-}" ]; then
  source jobs/methods.sh
  set_method "$METHOD"
fi
BASELINE_NAME=${BASELINE_NAME:-$PAIR_BASELINE}
source jobs/prepare_oprd_src.sh
activate_env
case "${OPRD_METHOD:-oprd}" in
  oprd) ;;
  opd)
    if [ "${REP_LAYER_WEIGHTING:-uniform}" != uniform ] || [ -n "${REP_LAYER_WEIGHTS:-}" ] \
        || [ "${REP_LAYER_RANGE:-all}" != all ]; then
      echo "OPRD_METHOD=opd takes no REP_LAYER_* options" >&2; exit 2
    fi
    export USE_REP_DISTILLATION=False REP_DISTILLATION_ONLY=False LOG_PROB_TOP_K=${OPD_TOP_K:-16} ;;
  *) echo "unknown OPRD_METHOD=$OPRD_METHOD (oprd or opd)" >&2; exit 2 ;;
esac
if [ -z "${EVAL_CKPT_STEP:-}" ]; then
  mkdir -p "$OUT_DIR/$RUN_NAME"
  exec 8>"$OUT_DIR/$RUN_NAME/.run.lock"
  flock -n 8 || { echo "another job is training $RUN_NAME" >&2; exit 1; }
fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
N_GPUS_PER_NODE=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES:?}" | grep -c .)
export N_GPUS_PER_NODE
echo "job $SLURM_JOB_ID run $RUN_NAME pair=$PAIR setting=${METHOD:-none} restart_count=${SLURM_RESTART_COUNT:-0} gpus=$N_GPUS_PER_NODE method=${OPRD_METHOD:-oprd} steps=$TOTAL_TRAINING_STEPS test_freq=$TEST_FREQ train=$TRAIN_SET weighting=${REP_LAYER_WEIGHTING:-uniform} layers=${REP_LAYER_RANGE:-all} distill_layers=${REP_DISTILLATION_LAYERS:-all} l2=${REP_L2_NORMALIZE:-False} fixed_weights=${REP_LAYER_WEIGHTS:-none} data_seed=${DATA_SEED:-default} baselines=$BASELINE_NAME"
gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk 'NR == 1')
if [ "${gpu_mib:-0}" -lt 100000 ]; then
  export ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.55} TEACHER_MICRO_BSZ=${TEACHER_MICRO_BSZ:-1} \
    ACTOR_MAX_TOKEN_LEN=${ACTOR_MAX_TOKEN_LEN:-18432}
  if [ "${PAIR_OFFLOAD_SMALL_GPUS:-0}" = 1 ]; then
    export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True} TEACHER_PARAM_OFFLOAD=${TEACHER_PARAM_OFFLOAD:-True}
  fi
else
  export TEACHER_MICRO_BSZ=${TEACHER_MICRO_BSZ:-4}
fi
echo "ROLLOUT_GPU_MEM=${ROLLOUT_GPU_MEM:-0.8 (upstream)} TEACHER_MICRO_BSZ=$TEACHER_MICRO_BSZ" \
  "ACTOR_MAX_TOKEN_LEN=${ACTOR_MAX_TOKEN_LEN:-upstream}"

CKPT_DIR=$OUT_DIR/$RUN_NAME/checkpoints
slim_args=(--ckpt-dir "$CKPT_DIR" --keep-full 2 ${KEEP_HF_EVERY:+--keep-hf-every $KEEP_HF_EVERY})
if [ "${PRUNE_EVALUATED_HF:-0}" = 1 ]; then
  slim_args+=(--drop-evaluated "$OUT_DIR/$RUN_NAME-val_step" --final-step "$TOTAL_TRAINING_STEPS")
fi
EVAL_STEP=${EVAL_CKPT_STEP:-}
if [ -n "$EVAL_STEP" ]; then
  EVAL_NAME=$RUN_NAME-val_step$EVAL_STEP
  EVAL_MODEL=$OUT_DIR/$RUN_NAME/checkpoints/global_step_$EVAL_STEP/actor/huggingface
  [ -f "$OUT_DIR/$EVAL_NAME/.done" ] && { echo "$EVAL_NAME already done"; exit 0; }
  test -f "$EVAL_MODEL/config.json"
  SRC=$OUT_DIR/$EVAL_NAME/oprd_src
else
  SRC=$OUT_DIR/$RUN_NAME/oprd_src
fi
case "$TRAIN_SET" in
  dapo) ;;
  dapo_no_test)
    export TRAIN_DATASET=$OUT_DIR/data/dapo_train_no_test.parquet
    [ -f "$TRAIN_DATASET" ] || python jobs/make_train_set.py dapo "$TRAIN_DATASET" ;;
  *) echo "unknown TRAIN_SET $TRAIN_SET" >&2; exit 1 ;;
esac
test -f "$STUDENT_MODEL_PATH/config.json"
test -f "$TEACHER_MODEL_PATH/config.json"
prepare_oprd_src "$SRC"
check_oprd_src "$SRC" "$STUDENT_MODEL_PATH"

export ACTOR_UPDATE_MEM_PROFILE=1 IS_PLOT=False
unset LR_SCHEDULER
unset ROCR_VISIBLE_DEVICES

run_oprd() {
  local name=$1 actor=$2
  shift 2
  mkdir -p "$OUT_DIR/$name"
  (
    cd "$SRC/verl"
    export PYTHONPATH=$PWD
    export ACTOR_MODEL_PATH=$actor REWARD_MODEL_PATH=${RUN_TEACHER_PATH:-$TEACHER_MODEL_PATH}
    export PROJECT_PATH=$OUT_DIR/$name CKPT_PATH=$OUT_DIR/$name/checkpoints
    export EXPERIMENT_NAME=$name PROJECT_NAME=$WANDB_PROJECT
    bash "$SRC/rep_distillation.sh" "$@"
  )
}

if [ -n "$EVAL_STEP" ]; then
  run_oprd "$EVAL_NAME" "$EVAL_MODEL" trainer.val_before_train=True trainer.val_only=True "trainer.logger=[console]"
  touch "$OUT_DIR/$EVAL_NAME/.done"
  if [ "${KEEP_HF_CHECKPOINTS:-0}" = 1 ] && [ "${PRUNE_EVALUATED_HF:-0}" = 1 ]; then
    python jobs/ckpt_slim.py "${slim_args[@]}" --once >> "$OUT_DIR/$RUN_NAME/ckpt_slim.log" 2>&1 \
      || echo "checkpoint pruning after the step-$EVAL_STEP evaluation failed" >&2
  fi
  read -ra results_args <<< "${RESULTS_ARGS:-}"
  python jobs/run_results.py final --if-ready --out-dir "$OUT_DIR" --name "$RUN_NAME" \
    --baseline-name "$BASELINE_NAME" ${results_args[@]+"${results_args[@]}"} \
    || echo "results/final of $RUN_NAME failed; run jobs/run_results.py final --force by hand" >&2
  exit 0
fi

for who in student teacher; do
  name=$BASELINE_NAME-val_$who
  [ -f "$OUT_DIR/$name/.done" ] && { echo "$name already done"; continue; }
  model=$STUDENT_MODEL_PATH
  [ "$who" = teacher ] && model=$TEACHER_MODEL_PATH
  run_oprd "$name" "$model" trainer.val_before_train=True trainer.val_only=True "trainer.logger=[console]"
  touch "$OUT_DIR/$name/.done"
done
read -ra results_args <<< "${RESULTS_ARGS:-}"
if [ "${BASELINES_ONLY:-0}" = 1 ] || [ ! -f "$OUT_DIR/$RUN_NAME/.baselines_logged" ]; then
  python jobs/run_results.py baselines --out-dir "$OUT_DIR" --name "$RUN_NAME" --baseline-name "$BASELINE_NAME" --no-wandb ${results_args[@]+"${results_args[@]}"}
  touch "$OUT_DIR/$RUN_NAME/.baselines_logged"
fi
if [ "${BASELINES_ONLY:-0}" = 1 ]; then
  exit 0
fi
export WANDB_RUN_ID=$RUN_NAME WANDB_RESUME=allow

if [ "${KEEP_HF_CHECKPOINTS:-0}" = 1 ]; then
  export MAX_CKPT_KEEP=null
  mkdir -p "$OUT_DIR/$RUN_NAME"
  python jobs/ckpt_slim.py "${slim_args[@]}" >> "$OUT_DIR/$RUN_NAME/ckpt_slim.log" 2>&1 &
  slim_pid=$!
elif [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
  latest=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt")
  for d in $(ls -d "$CKPT_DIR"/global_step_* 2>/dev/null \
      | awk -F'global_step_' '{print $NF, $0}' | sort -n | head -n -2 | cut -d' ' -f2-); do
    [ "$d" = "$CKPT_DIR/global_step_$latest" ] && continue
    echo "pruning old checkpoint $d"
    rm -rf "$d"
  done
fi

submit_ckpt_evals() {
  local latest d step marker jid eval_args sbatch_bin
  latest=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null) || return 0
  read -ra eval_args <<< "${EVAL_SBATCH_ARGS:---gres=gpu:1 --cpus-per-task=16 --mem=160G --time=04:00:00}"
  sbatch_bin=$(command -v sbatch || echo /opt/slurm/bin/sbatch)
  for d in "$CKPT_DIR"/global_step_*; do
    step=${d##*_}
    [[ $step =~ ^[0-9]+$ ]] && [ "$step" -le "$latest" ] && [ $((step % EVAL_CKPT_EVERY)) -eq 0 ] || continue
    marker=$OUT_DIR/$RUN_NAME/.eval_submitted_$step
    [ -f "$marker" ] && continue
    [ -f "$d/actor/huggingface/config.json" ] || continue
    grep -q " - Step $step: .*'val-core/" "$OUT_DIR/$RUN_NAME/logs/terminal/$RUN_NAME.log" 2>/dev/null && continue
    if jid=$(cd jobs && env -u RAY_TMP -u RAY_ADDRESS -u ROLLOUT_GPU_MEM -u TEACHER_MICRO_BSZ \
        -u WANDB_RUN_ID -u WANDB_RESUME -u N_GPUS_PER_NODE \
        "$sbatch_bin" --parsable --job-name="$RUN_NAME-val_step$step" "${eval_args[@]}" \
        --export="ALL,RUN_NAME=$RUN_NAME,EVAL_CKPT_STEP=$step" train.slurm); then
      echo "$jid" > "$marker"
      echo "$(date '+%F %T') step $step: eval job $jid"
    else
      echo "$(date '+%F %T') step $step: eval submission failed, retried later"
    fi
  done
}
if [ -n "${EVAL_CKPT_EVERY:-}" ]; then
  (while true; do submit_ckpt_evals || true; sleep 300; done) >> "$OUT_DIR/$RUN_NAME/eval_submit.log" 2>&1 &
  eval_pid=$!
  trap 'kill "$eval_pid" 2>/dev/null || true' EXIT
fi

if [ "${SELF_DISTILL:-0}" = 1 ]; then
  RUN_TEACHER_PATH=$STUDENT_MODEL_PATH
fi
trained() { [ "$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)" -ge "$TOTAL_TRAINING_STEPS" ]; }
attempt=0
until trained || run_oprd "$RUN_NAME" "$STUDENT_MODEL_PATH" trainer.rollout_data_dir="$OUT_DIR/$RUN_NAME/rollouts" \
    ${DATA_SEED:+data.shuffle=True data.seed=$DATA_SEED}; do
  attempt=$((attempt + 1))
  [ "$attempt" -le "${TRAIN_RETRIES:-2}" ] || exit 1
  echo "$(date '+%F %T') training of $RUN_NAME failed; restart $attempt of ${TRAIN_RETRIES:-2} in 60 s from step" \
    "$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)" >&2
  sleep 60
done
if [ -n "${slim_pid:-}" ]; then
  kill "$slim_pid" 2>/dev/null || true
  python jobs/ckpt_slim.py "${slim_args[@]}" --once >> "$OUT_DIR/$RUN_NAME/ckpt_slim.log" 2>&1
fi
if [ -n "${eval_pid:-}" ]; then
  kill "$eval_pid" 2>/dev/null || true
  submit_ckpt_evals >> "$OUT_DIR/$RUN_NAME/eval_submit.log" 2>&1
fi
python jobs/run_results.py final --out-dir "$OUT_DIR" --name "$RUN_NAME" --baseline-name "$BASELINE_NAME" ${results_args[@]+"${results_args[@]}"}
