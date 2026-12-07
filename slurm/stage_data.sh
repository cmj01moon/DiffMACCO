#!/bin/bash
# Stage training and evaluation images on the allocated node's local disk.
# Runs inside a Slurm job (never on the master node). Safe for concurrent jobs
# on the same node: one flock, marker files, and image counts.
set -euo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "run inside a Slurm allocation" >&2; exit 2; }
LOCAL=/local_datasets/cmj01moon
NAS=/data/cmj01moon
mkdir -p "$LOCAL"
exec 9>"$LOCAL/.diffmacco_stage.lock"
flock 9

count() { ls -f "$1" | grep -c "$2" || true; }

# CC3M training subset (manifest local_path points here).
TRAIN=$LOCAL/cc3m_subset
if [ ! -f "$TRAIN/.extracted" ]; then
  mkdir -p "$TRAIN"
  tar -xf "$NAS/dataset_archives/cc3m_subset.tar" -C "$TRAIN"
  n=$(count "$TRAIN/images" '[^.]\.'); [ "$n" -eq 48783 ] || { echo "train images $n != 48783" >&2; exit 1; }
  touch "$TRAIN/.extracted"
fi

EVAL=$LOCAL/diffmacco_eval
FIQ=$EVAL/fashioniq
if [ ! -f "$FIQ/.extracted" ]; then
  mkdir -p "$FIQ"
  tar -xf "$NAS/datasets/cir_public_20261007/FashionIQ/images.tar" -C "$FIQ"
  touch "$FIQ/.extracted"
fi
CIRCO=$EVAL/circo
if [ ! -f "$CIRCO/.extracted" ]; then
  mkdir -p "$CIRCO"
  tar -xf "$NAS/datasets/cir_public_20261007/CIRCO/COCO2017_unlabeled/unlabeled2017.tar" -C "$CIRCO"
  n=$(count "$CIRCO/unlabeled2017" '\.jpg$'); [ "$n" -eq 123403 ] || { echo "CIRCO images $n != 123403" >&2; exit 1; }
  touch "$CIRCO/.extracted"
fi
echo "staged on $(hostname): $(df -BG --output=avail /local_datasets | tail -1) free"
