#!/usr/bin/env bash
# Train a skrl agent for a fixed number of iterations and, if the process dies, resume from the newest checkpoint of
# the run it started, for the iterations still to go (up to MAX_RESTARTS times).
#
# Size a run by time rather than by the yaml's trainer.timesteps: one iteration is `rollouts` environment steps, so
#   ITERATIONS = hours * 3600 * (environment steps per second) / rollouts
# e.g. 8 h at the 8.9 steps/s the S500 + PX4 hover task runs at with 4096 envs on an RTX 4080 SUPER, with
# rollouts 128: 8 * 3600 * 8.9 / 128 = ~2000.
#
# Run it from an environment with Isaac Lab, from any directory:
#   TASK=Isaac-castor-s500-px4-payload-decentralized-hovering-v0 EXPERIMENT_DIR=mappo_castor_s500_px4_hover \
#   NUM_ENVS=4096 ITERATIONS=2000 SKRL_PATH=~/skrl scripts/skrl/train_resumable.sh agent.agent.mini_batches=8
#
# Variables:
#   TASK            task name (required)
#   EXPERIMENT_DIR  the agent yaml's agent.experiment.directory; runs land in logs/skrl/<EXPERIMENT_DIR> (required)
#   NUM_ENVS        4096        ITERATIONS    2000        ROLLOUTS  128 (the yaml's agent.rollouts)
#   SEED            42          ALGORITHM     MAPPO       MAX_RESTARTS 3
#   SKRL_PATH       checkout of the skrl fork the agent yamls need (see the README); put first on PYTHONPATH if set
#   LOG             output of all attempts (default logs/skrl/<EXPERIMENT_DIR>/train_<start time>.log)
# Other arguments go to train.py as Hydra overrides; agent.agent.mini_batches=8 keeps a 4096-env PPO update within
# 16 GB of GPU memory.
set -u
: "${TASK:?set TASK}" "${EXPERIMENT_DIR:?set EXPERIMENT_DIR}"
NUM_ENVS=${NUM_ENVS:-4096}
ITERATIONS=${ITERATIONS:-2000}
ROLLOUTS=${ROLLOUTS:-128}
SEED=${SEED:-42}
ALGORITHM=${ALGORITHM:-MAPPO}
MAX_RESTARTS=${MAX_RESTARTS:-3}

cd "$(dirname "$0")/../.."
ROOT=logs/skrl/$EXPERIMENT_DIR
mkdir -p "$ROOT"
LOG=${LOG:-$ROOT/train_$(date +%Y-%m-%d_%H-%M-%S).log}
export PYTHONPATH=${SKRL_PATH:+$SKRL_PATH:}$PWD/exts/MARL_mav_carry_ext${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TQDM_MININTERVAL=${TQDM_MININTERVAL:-30}  # keep the progress bar from flooding the log

# run directories newer than this marker are the ones this launcher started
marker=$(mktemp)
trap 'rm -f "$marker"' EXIT
common=(--task "$TASK" --headless --num_envs "$NUM_ENVS" --algorithm "$ALGORITHM" --seed "$SEED")
echo "[runner] start $(date) commit $(git rev-parse --short HEAD) iterations $ITERATIONS args: ${common[*]} $*" >> "$LOG"
python -u scripts/skrl/train.py "${common[@]}" --max_iterations "$ITERATIONS" "$@" >> "$LOG" 2>&1
code=$?

done_steps=0
attempt=0
while [ $code -ne 0 ] && [ $attempt -lt "$MAX_RESTARTS" ]; do
  attempt=$((attempt + 1))
  resume=()
  run=$(find "$ROOT" -mindepth 1 -maxdepth 1 -type d -newer "$marker" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
  ckpt=$( [ -n "$run" ] && ls -v "$run"/checkpoints/agent_*.pt 2>/dev/null | tail -1 )
  if [ -n "$ckpt" ]; then
    # a resumed run counts its steps from zero, so add up what each attempt finished
    step=$(basename "$ckpt" .pt)
    done_steps=$((done_steps + ${step#agent_}))
    resume=(--resume --checkpoint "$ckpt")
  fi
  touch "$marker"
  left=$(( (ITERATIONS * ROLLOUTS - done_steps + ROLLOUTS - 1) / ROLLOUTS ))
  echo "[runner] exit $code at $(date); restart $attempt with $left iterations ${ckpt:-from scratch}" >> "$LOG"
  [ $left -le 0 ] && break
  sleep 60
  python -u scripts/skrl/train.py "${common[@]}" --max_iterations "$left" "$@" "${resume[@]}" >> "$LOG" 2>&1
  code=$?
done
echo "[runner] finished with exit $code at $(date)" >> "$LOG"
exit $code
