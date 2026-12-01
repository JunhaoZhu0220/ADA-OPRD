METHODS="uniform eqshare equal focus1_10 focus11_19 focus20_28 gap_robust uncertainty dwa gradnorm curriculum
  curriculum_rev outcome last28 deep20_28 mid11_19 shallow1_10 every4 opd opsd timing_uniform timing_deep20_28"

set_method() {
  local method=$1 weights
  export OPRD_METHOD=oprd REP_LAYER_WEIGHTING=uniform REP_LAYER_RANGE=all REP_LAYER_RANGE_SHARE=1.0 \
    REP_DISTILLATION_LAYERS=all
  unset REP_LAYER_WEIGHTS REP_GAP_CLIP REP_GAP_CAP REP_CURRICULUM_END_TILT ADA_TEACHER_HINT SELF_DISTILL
  case $method in
    last28|deep20_28|mid11_19|shallow1_10|every4|timing_deep20_28)
      if [ "$PAIR_LAYERS" != 28 ]; then
        echo "method $method names layers of a 28-layer pair; this pair has $PAIR_LAYERS" >&2
        return 2
      fi ;;
  esac
  case $method in
    uniform|timing_uniform) ;;
    equal) export REP_LAYER_WEIGHTING=equal ;;
    eqshare|focus1_10|focus11_19|focus20_28)
      weights=PAIR_WEIGHTS_$method
      if [ -z "${!weights:-}" ]; then
        echo "method $method: no static weights for this pair; make them with analysis/static_weights.py and" \
          "set $weights in jobs/pairs/" >&2
        return 2
      fi
      export REP_LAYER_WEIGHTS=${!weights} ;;
    gap_robust) export REP_LAYER_WEIGHTING=gap REP_GAP_CLIP=3.0 REP_GAP_CAP=1.5 ;;
    uncertainty|dwa|gradnorm|outcome) export REP_LAYER_WEIGHTING=$method ;;
    curriculum) export REP_LAYER_WEIGHTING=curriculum REP_CURRICULUM_END_TILT=2.0 ;;
    curriculum_rev) export REP_LAYER_WEIGHTING=curriculum REP_CURRICULUM_END_TILT=-2.0 ;;
    last28) export REP_LAYER_RANGE=28-28 ;;
    deep20_28) export REP_LAYER_RANGE=20-28 ;;
    mid11_19) export REP_LAYER_RANGE=11-19 ;;
    shallow1_10) export REP_LAYER_RANGE=1-10 ;;
    every4)
      weights=$(printf '0,0,0,0.14285714285714285,%.0s' 1 2 3 4 5 6 7)
      export REP_LAYER_WEIGHTS="[${weights%,}]" ;;
    opd) export OPRD_METHOD=opd ;;
    opsd) export OPRD_METHOD=opd SELF_DISTILL=1 ADA_TEACHER_HINT=answer ;;
    timing_deep20_28) export REP_DISTILLATION_LAYERS=20-28 ;;
    *) echo "unknown method $method (one of: $(echo $METHODS))" >&2; return 2 ;;
  esac
  case $method in
    timing_*) export TOTAL_TRAINING_STEPS=10 TEST_FREQ=-1 SAVE_FREQ=-1 KEEP_HF_CHECKPOINTS=0 WANDB_MODE=offline
      unset EVAL_CKPT_EVERY ;;
  esac
}

run_name() {
  case $1 in
    baselines) echo "$PAIR_BASELINE" ;;
    timing_*) echo "$PAIR_RUN-$1" ;;
    *) echo "$PAIR_RUN-$1-s$TOTAL_TRAINING_STEPS${SEED_SUFFIX:-}" ;;
  esac
}
