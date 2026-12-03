# Common preamble for scripts/lerobot/*.sh: loads env.sh, the shared helpers and the experiment settings file given as
# the first argument (a path, e.g. configs/pusht/diffusion.env). See docs/configuration.md for the settings.
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
source "$PROJ/scripts/lib/common.sh"
CONFIG="${1:-}"
[ -n "$CONFIG" ] || { echo "usage: bash $0 CONFIG_FILE   (e.g. configs/pusht/diffusion.env)"; exit 2; }
[ -f "$CONFIG" ] || CONFIG="$PROJ/$CONFIG"
[ -f "$CONFIG" ] || { echo "settings file not found: $1"; exit 2; }
shift
SEED_FROM_ENV="${TRAIN_SEED:-}"
POLICY_PATH=""; TRAIN_STEPS=""; SAVE_FREQ=""; TRAIN_ARGS=(); EVAL_VARIANTS=(); LATENCY_VARIANTS=""; LABEL=""
source "$CONFIG"
# TRAIN_SEED=<seed> in the environment trains (and evaluates) the same experiment with another training seed, in its
# own run folder RUN_NAME_train_seed<seed>.
if [ -n "$SEED_FROM_ENV" ] && [ "$SEED_FROM_ENV" != "$TRAIN_SEED" ]; then
  TRAIN_SEED="$SEED_FROM_ENV"; RUN_NAME="${RUN_NAME}_train_seed$TRAIN_SEED"; LABEL="${LABEL:+$LABEL, }training seed $TRAIN_SEED"
fi
for v in RUN_NAME ENV_TYPE EVAL_SEEDS EVAL_EPISODES EVAL_BATCH; do
  [ -n "${!v}" ] || { echo "$CONFIG does not set $v"; exit 2; }
done
LABEL="${LABEL:-$RUN_NAME}"
RES="$RESULTS_DIR/$RUN_NAME"; mkdir -p "$RES"
UTILS=(-m robot_policy_eval.lerobot_runs)

# The policy to evaluate: POLICY_PATH if the settings file names one (a Hub id or a folder), else the final
# checkpoint of this experiment's training run (from results/RUN_NAME/train_summary.json).
final_policy() {
  if [ -n "$POLICY_PATH" ]; then echo "$POLICY_PATH"; return; fi
  "$PY" -c "import json,os,sys;print(os.path.join(os.environ['PROJ'],json.load(open(sys.argv[1]))['final_checkpoint']))" \
    "${1:-$RES}/train_summary.json" 2>/dev/null | sed 's|$|/pretrained_model|'
}
policy_exists() { [ -n "$POLICY_PATH" ] || [ -d "$1" ]; }
