#!/bin/bash
#SBATCH --account=ugrad
#SBATCH --partition=batch_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/data/cmj01moon/repos/DiffMACCO/logs/%x-%j.out
#SBATCH --error=/data/cmj01moon/repos/DiffMACCO/logs/%x-%j.err
# Usage: sbatch -J <name> slurm/train_eval.sbatch configs/<config>.yaml <name> [extra train.py args, e.g. --seed N]
set -euo pipefail
CONFIG=$1; NAME=$2; shift 2; EXTRA=("$@")
REPO=/data/cmj01moon/repos/DiffMACCO
PY=/data/cmj01moon/anaconda3/envs/macco/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$REPO"
bash slurm/stage_data.sh
source slurm/eval_args.sh
OUT=/local_datasets/cmj01moon/diffmacco_runs/$NAME
SAVE=$REPO/runs/$NAME
mkdir -p "$SAVE"
persist() {  # small outputs + final checkpoint go to NAS
  for f in config.json parameters.json metrics.jsonl last.pt; do
    [ -f "$OUT/train/$f" ] && cp "$OUT/train/$f" "$SAVE/$f.tmp" && mv "$SAVE/$f.tmp" "$SAVE/$f"
  done
  [ -d "$OUT/eval" ] && cp "$OUT/eval/results."* "$SAVE/" 2>/dev/null || true
}
trap persist EXIT
if [ ! -f "$OUT/train/last.pt" ]; then
  "$PY" -u scripts/train.py --config "$CONFIG" --allow-server-paths --output-dir "$OUT/train" "${EXTRA[@]}"
fi
"$PY" -u scripts/evaluate_benchmarks.py --checkpoint "$OUT/train/last.pt" --name "$NAME" \
  --output-dir "$OUT/eval" "${EVAL_ARGS[@]}"
