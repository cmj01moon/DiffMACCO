# Shared evaluation arguments (sourced by the sbatch scripts).
EVAL_ROOT=/local_datasets/cmj01moon/diffmacco_eval
ANN=/data/cmj01moon/datasets/cir_public_20261007
EVAL_ARGS=(
  --fashioniq-root "$EVAL_ROOT/fashioniq"
  --fashioniq-annotations "$ANN/FashionIQ"
  --circo-root "$EVAL_ROOT/circo"
  --circo-listing "$ANN/CIRCO/COCO2017_unlabeled/unlabeled2017.tar.list"
  --circo-annotations "$ANN/CIRCO/annotations/val.json"
)
