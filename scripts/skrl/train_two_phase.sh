#!/usr/bin/env bash
# Two-phase MAPPO training of the S500 + PX4 hover task, in tmux session "train":
#   phase 1  hold_still_weight 0,    586 iterations (75,008 env steps), from scratch          experiment s500_px4_v3_p1
#   phase 2  hold_still_weight 0.5, 1014 iterations, resumed from phase 1's agent_75000.pt    experiment s500_px4_v3_p2
# both with mini_batches 4 and entropy_loss_scale 0.01 on top of the agent yaml (whose max_log_std 0 caps the std at
# 1). Each phase runs through train_resumable.sh, so a process that dies resumes from its newest checkpoint.
# Window "phases" runs the phases; window "watch" runs scripts/tools/watch_std.py, which logs the run every 5 minutes
# to logs/skrl/watch.log and stops it if the policy std is still above 0.85 at 15,000 steps or a loss turns NaN.
#
# Run it from the Isaac Lab Python environment, from any directory (an active conda env is activated again in both
# tmux windows):
#   NUM_ENVS=3072 SKRL_PATH=~/skrl scripts/skrl/train_two_phase.sh
#   tmux attach -t train          (Ctrl-b then d to detach, Ctrl-b then n for the next window)
#
# Variables:
#   NUM_ENVS   3072 fits 16 GB with mini_batches 4 (peak 15.7 GB with the desktop's 0.5 GB, RTX 4080 SUPER); 4096 does not
#   SEED       42
#   SKRL_PATH  checkout of the skrl fork the agent yamls need (see the README)
#   CONDA_ENV  conda env to activate in the tmux windows (default: the active one)
# Logs, in logs/skrl/mappo_castor_s500_px4_hover: two_phase_<start>.log (this script), train_<start>_p1.log and
# train_<start>_p2.log (train.py); the watcher's in logs/skrl/watch.log.
set -u
NUM_ENVS=${NUM_ENVS:-3072}
SEED=${SEED:-42}
export TASK=Isaac-castor-s500-px4-payload-decentralized-hovering-v0
export EXPERIMENT_DIR=mappo_castor_s500_px4_hover  # the agent yaml's agent.experiment.directory
cd "$(dirname "$0")/../.."

if [ "${1:-}" != "--phases" ]; then
  # start the tmux session: the phases in window "phases", the watcher in window "watch"
  if tmux has-session -t train 2>/dev/null; then
    echo "tmux session \"train\" already exists: tmux attach -t train, or end it with tmux kill-session -t train" >&2
    exit 1
  fi
  start=$(date +%Y-%m-%d_%H-%M-%S)  # the format of the run directory names, which the watcher compares with it
  setup=""
  CONDA_ENV=${CONDA_ENV:-${CONDA_DEFAULT_ENV:-}}
  if [ -n "$CONDA_ENV" ] && [ -n "${CONDA_EXE:-}" ]; then
    setup="source $(printf %q "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh") && conda activate $(printf %q "$CONDA_ENV") && "
  fi
  vars="NUM_ENVS=$(printf %q "$NUM_ENVS") SEED=$(printf %q "$SEED") SKRL_PATH=$(printf %q "${SKRL_PATH:-}") START=$start"
  tmux new-session -d -s train -n phases -c "$PWD"
  tmux send-keys -t train:phases "${setup}${vars} scripts/skrl/train_two_phase.sh --phases" Enter
  tmux new-window -d -t train -n watch -c "$PWD"
  tmux send-keys -t train:watch "${setup}python scripts/tools/watch_std.py --since $start" Enter
  echo "started tmux session \"train\" at $start (tmux attach -t train)"
  exit 0
fi

START=${START:-$(date +%Y-%m-%d_%H-%M-%S)}
ROOT=logs/skrl/$EXPERIMENT_DIR
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/two_phase_$START.log") 2>&1
export NUM_ENVS SEED
OVERRIDES=(agent.agent.mini_batches=4 agent.agent.entropy_loss_scale=0.01)
# run directories newer than this marker are the ones this script started
marker=$(mktemp)
trap 'rm -f "$marker"' EXIT

echo "[two-phase] start $(date) commit $(git rev-parse --short HEAD) num_envs $NUM_ENVS seed $SEED skrl ${SKRL_PATH:-(not set)}"
echo "[two-phase] phase 1: 586 iterations, hold_still_weight 0.0; log $ROOT/train_${START}_p1.log"
ITERATIONS=586 LOG=$ROOT/train_${START}_p1.log scripts/skrl/train_resumable.sh "${OVERRIDES[@]}" \
  env.hold_still_weight=0.0 agent.agent.experiment.experiment_name=s500_px4_v3_p1
echo "[two-phase] phase 1 ended with exit $? at $(date)"

# a run that train_resumable.sh restarted opens a new directory and counts its steps from zero, so agent_75000.pt can
# only be in the first one
ckpt=""
runs=$(find "$ROOT" -mindepth 1 -maxdepth 1 -type d -name '*_s500_px4_v3_p1' -newer "$marker" | sort)
for run in $runs; do
  if [ -f "$run/checkpoints/agent_75000.pt" ]; then
    ckpt=$run/checkpoints/agent_75000.pt
    break
  fi
done
if [ -z "$ckpt" ]; then
  echo "[two-phase] STOP: no checkpoints/agent_75000.pt in phase 1's run directory (${runs:-none found}); phase 2 not started"
  exit 1
fi

echo "[two-phase] phase 2: 1014 iterations, hold_still_weight 0.5, from $ckpt; log $ROOT/train_${START}_p2.log"
ITERATIONS=1014 LOG=$ROOT/train_${START}_p2.log scripts/skrl/train_resumable.sh "${OVERRIDES[@]}" \
  env.hold_still_weight=0.5 agent.agent.experiment.experiment_name=s500_px4_v3_p2 --resume --checkpoint "$ckpt"
code=$?
echo "[two-phase] phase 2 ended with exit $code at $(date)"
exit $code
