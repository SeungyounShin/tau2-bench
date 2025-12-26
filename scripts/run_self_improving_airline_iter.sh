#!/usr/bin/env bash
set -euo pipefail

###############################################################################
# Self-improving loop for tau2 airline: iter2 -> train -> reflect -> iter3 -> test
#
# Usage:
#   cd /home/robin/tau2-bench
#   source .venv/bin/activate
#   bash scripts/run_self_improving_airline_iter.sh
#
# You can override any config via env vars, e.g.:
#   START_INSTRUCTION_FILE=... REFLECTION_CHUNK_SIZE=1 bash scripts/run_self_improving_airline_iter.sh
###############################################################################

# --- Config (override via env vars) ------------------------------------------

# Base / runtime
DOMAIN="${DOMAIN:-airline}"
TASK_SET_NAME="${TASK_SET_NAME:-airline}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
TEST_SPLIT="${TEST_SPLIT:-test}"

# Models
AGENT_LLM="${AGENT_LLM:-gpt-4.1}"
AGENT_LLM_ARGS="${AGENT_LLM_ARGS:-{\"temperature\":0.0}}"
USER_IMPL="${USER_IMPL:-user_simulator}"
USER_LLM="${USER_LLM:-gpt-4.1}"
USER_LLM_ARGS="${USER_LLM_ARGS:-{\"temperature\":0.0}}"

# Concurrency / trials
NUM_TRIALS="${NUM_TRIALS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-10}"
MAX_STEPS="${MAX_STEPS:-200}"
MAX_ERRORS="${MAX_ERRORS:-10}"

# Reflection generation
REFLECTION_MODEL="${REFLECTION_MODEL:-gpt-4.1}"
REFLECTION_MODEL_ARGS="${REFLECTION_MODEL_ARGS:-{\"temperature\":0.2}}"
REFLECTION_CHUNK_SIZE="${REFLECTION_CHUNK_SIZE:-1}"      # 1 = per-simulation reflection
REFLECTION_MAX_MSG_CHARS="${REFLECTION_MAX_MSG_CHARS:-600}"
REFLECTION_MAX_TRAJ_CHARS="${REFLECTION_MAX_TRAJ_CHARS:-6000}"

# Merge + rewrite
MERGE_MODEL="${MERGE_MODEL:-gpt-4.1}"
MERGE_MODEL_ARGS="${MERGE_MODEL_ARGS:-{\"temperature\":0.2}}"
MERGE_BATCH_SIZE="${MERGE_BATCH_SIZE:-10}"
REWRITE_MODEL="${REWRITE_MODEL:-gpt-4.1}"
REWRITE_MODEL_ARGS="${REWRITE_MODEL_ARGS:-{\"temperature\":0.2}}"
REWRITE_MAX_INSTRUCTION_LINES="${REWRITE_MAX_INSTRUCTION_LINES:-18}"
REWRITE_STYLE="${REWRITE_STYLE:-concise}" # concise|detailed

# Paths
TAU2_BENCH_ROOT="${TAU2_BENCH_ROOT:-/home/robin/tau2-bench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$TAU2_BENCH_ROOT/outputs/self_improving}"

# Iteration naming
ITER2_TAG="${ITER2_TAG:-gpt-41_iter2}"
ITER3_TAG="${ITER3_TAG:-gpt-41_iter3}"

# The instruction file used for the *train run* that produces iter3 reflections.
# You said you already have this:
START_INSTRUCTION_FILE="${START_INSTRUCTION_FILE:-$TAU2_BENCH_ROOT/outputs/self_improving/airline_train_run_gpt-41_per_sim/rewritten/rewritten_system_prompt.txt}"

# Optional: cap tasks for quick smoke (0 = all tasks in split)
TRAIN_NUM_TASKS="${TRAIN_NUM_TASKS:-0}"
TEST_NUM_TASKS="${TEST_NUM_TASKS:-0}"

# ---------------------------------------------------------------------------

cd "$TAU2_BENCH_ROOT"

if [[ ! -f "$START_INSTRUCTION_FILE" ]]; then
  echo "[ERR] START_INSTRUCTION_FILE not found: $START_INSTRUCTION_FILE" >&2
  exit 1
fi

TS="$(date +%Y%m%d_%H%M%S)"

TRAIN_SAVE_TO="airline_${TRAIN_SPLIT}_run_${ITER2_TAG}_${TS}"
TEST_SAVE_TO="airline_${TEST_SPLIT}_run_${ITER3_TAG}_${TS}"

TRAIN_OUT_DIR="$OUTPUT_ROOT/${TRAIN_SAVE_TO}"
REFLECTIONS_DIR="$TRAIN_OUT_DIR/reflections"
MERGED_INSIGHTS="$TRAIN_OUT_DIR/merged_insights.json"
REWRITTEN_DIR="$TRAIN_OUT_DIR/rewritten"
ITER3_INSTRUCTION_FILE="$REWRITTEN_DIR/rewritten_system_prompt.txt"

echo "[INFO] Train save_to: $TRAIN_SAVE_TO"
echo "[INFO] Train out_dir: $TRAIN_OUT_DIR"
echo "[INFO] Using START_INSTRUCTION_FILE: $START_INSTRUCTION_FILE"

# -------------------- 1) Run TRAIN with iter2 instruction --------------------

TRAIN_EXTRA_ARGS=()
if [[ "$TRAIN_NUM_TASKS" != "0" ]]; then
  TRAIN_EXTRA_ARGS+=(--num-tasks "$TRAIN_NUM_TASKS")
fi

tau2 run \
  --domain "$DOMAIN" \
  --task-set-name "$TASK_SET_NAME" \
  --task-split-name "$TRAIN_SPLIT" \
  --agent llm_agent \
  --agent-instruction-file "$START_INSTRUCTION_FILE" \
  --agent-llm "$AGENT_LLM" \
  --agent-llm-args "$AGENT_LLM_ARGS" \
  --user "$USER_IMPL" \
  --user-llm "$USER_LLM" \
  --user-llm-args "$USER_LLM_ARGS" \
  --num-trials "$NUM_TRIALS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --max-steps "$MAX_STEPS" \
  --max-errors "$MAX_ERRORS" \
  --save-to "$TRAIN_SAVE_TO" \
  "${TRAIN_EXTRA_ARGS[@]}"

TRAIN_RUN_FILE="$TAU2_BENCH_ROOT/data/simulations/${TRAIN_SAVE_TO}.json"
if [[ ! -f "$TRAIN_RUN_FILE" ]]; then
  echo "[ERR] Expected train run file not found: $TRAIN_RUN_FILE" >&2
  exit 1
fi

# -------------------- 2) Write reflections from TRAIN run --------------------

python3 -m tau2.self_improving.write_reflections \
  --run-file "$TRAIN_RUN_FILE" \
  --out-dir "$TRAIN_OUT_DIR" \
  --chunk-size "$REFLECTION_CHUNK_SIZE" \
  --reflection-model "$REFLECTION_MODEL" \
  --reflection-model-args "$REFLECTION_MODEL_ARGS" \
  --max-msg-chars "$REFLECTION_MAX_MSG_CHARS" \
  --max-traj-chars "$REFLECTION_MAX_TRAJ_CHARS"

if [[ ! -d "$REFLECTIONS_DIR" ]]; then
  echo "[ERR] Reflections dir not found: $REFLECTIONS_DIR" >&2
  exit 1
fi

# -------------------- 3) Merge reflections -> merged_insights.json ----------

python3 -m tau2.self_improving.merge_reflections \
  --reflections-dir "$REFLECTIONS_DIR" \
  --out-file "$MERGED_INSIGHTS" \
  --merge-model "$MERGE_MODEL" \
  --merge-model-args "$MERGE_MODEL_ARGS" \
  --batch-size "$MERGE_BATCH_SIZE"

if [[ ! -f "$MERGED_INSIGHTS" ]]; then
  echo "[ERR] merged_insights not found: $MERGED_INSIGHTS" >&2
  exit 1
fi

# -------------------- 4) Rewrite system prompt (iter3) -----------------------

python3 -m tau2.self_improving.rewrite_system_prompt \
  --run-file "$TRAIN_RUN_FILE" \
  --merged-insights "$MERGED_INSIGHTS" \
  --out-dir "$REWRITTEN_DIR" \
  --rewrite-model "$REWRITE_MODEL" \
  --rewrite-model-args "$REWRITE_MODEL_ARGS" \
  --max-instruction-lines "$REWRITE_MAX_INSTRUCTION_LINES" \
  --style "$REWRITE_STYLE"

if [[ ! -f "$ITER3_INSTRUCTION_FILE" ]]; then
  echo "[ERR] iter3 rewritten prompt not found: $ITER3_INSTRUCTION_FILE" >&2
  exit 1
fi

echo "[INFO] Iter3 instruction file: $ITER3_INSTRUCTION_FILE"

# -------------------- 5) Run TEST with iter3 instruction ---------------------

TEST_EXTRA_ARGS=()
if [[ "$TEST_NUM_TASKS" != "0" ]]; then
  TEST_EXTRA_ARGS+=(--num-tasks "$TEST_NUM_TASKS")
fi

tau2 run \
  --domain "$DOMAIN" \
  --task-set-name "$TASK_SET_NAME" \
  --task-split-name "$TEST_SPLIT" \
  --agent llm_agent \
  --agent-instruction-file "$ITER3_INSTRUCTION_FILE" \
  --agent-llm "$AGENT_LLM" \
  --agent-llm-args "$AGENT_LLM_ARGS" \
  --user "$USER_IMPL" \
  --user-llm "$USER_LLM" \
  --user-llm-args "$USER_LLM_ARGS" \
  --num-trials "$NUM_TRIALS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --max-steps "$MAX_STEPS" \
  --max-errors "$MAX_ERRORS" \
  --save-to "$TEST_SAVE_TO" \
  "${TEST_EXTRA_ARGS[@]}"

echo "[OK] Done."
echo "[OK] Train run file: $TRAIN_RUN_FILE"
echo "[OK] Iter3 prompt: $ITER3_INSTRUCTION_FILE"
echo "[OK] Test run saved to: $TAU2_BENCH_ROOT/data/simulations/${TEST_SAVE_TO}.json"


