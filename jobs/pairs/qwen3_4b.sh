export STUDENT_MODEL_PATH=${QWEN3_STUDENT_MODEL_PATH:-$HF_HOME/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554}
export TEACHER_MODEL_PATH=${QWEN3_TEACHER_MODEL_PATH:-$HF_HOME/hub/models--nvidia--Nemotron-Research-GooseReason-4B-Instruct/snapshots/82197937b873740604d04f3df7bab0decefe5ab5}
PAIR_LAYERS=36
PAIR_RUN=ada-qwen3-4b
PAIR_BASELINE=ada-qwen3-4b-baselines
export TEST_FILE=${TEST_FILE:-'["../datasets/test_data/AIME25/test.parquet", "../datasets/test_data/AIMO/test.parquet", "../datasets/test_data/AIME24/test.parquet"]'}
export RESULTS_ARGS=${RESULTS_ARGS:---no-paper --student-label Qwen3-4B-Instruct --teacher-label GooseReason-4B --benchmarks AIME24=AIME24,AIME25=AIME25,AMC23=AIMO}
source "$ADA_ROOT/jobs/pairs/large_pair.sh"
