export STUDENT_MODEL_PATH=${LLAMA_STUDENT_MODEL_PATH:-$HF_HOME/hub/models--unsloth--Llama-3.2-3B-Instruct/snapshots/006f5dcd1393c3add266de40994ba96225e9689d}
export TEACHER_MODEL_PATH=${LLAMA_TEACHER_MODEL_PATH:-$HF_HOME/hub/models--sunblaze-ucb--Llama-3.2-3B-Instruct-GRPO-MATH-1EPOCH/snapshots/275f9b44183d543dcd12d97b90c5b4f8fa268a62}
PAIR_LAYERS=28
PAIR_RUN=ada-llama3.2-3b
PAIR_BASELINE=ada-llama3.2-3b-baselines
export TEST_FILE=${TEST_FILE:-'["../datasets/test_data/AIME25/test.parquet", "../datasets/test_data/AIMO/test.parquet", "../datasets/test_data/AIME24/test.parquet", "../datasets/test_data/MATH-500/test.parquet"]'}
export RESULTS_ARGS=${RESULTS_ARGS:---no-paper --student-label Llama-3.2-3B-Instruct --teacher-label Llama-3.2-3B-GRPO-MATH --benchmarks AIME24=AIME24,AIME25=AIME25,AMC23=AIMO,MATH-500=MATH-500}
source "$ADA_ROOT/jobs/pairs/large_pair.sh"
