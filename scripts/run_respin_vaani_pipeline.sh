#!/usr/bin/env bash
# End to end, from public data: Vaani splits -> train on RESPIN + Vaani -> pseudo-label untranscribed Vaani with the
# best checkpoint -> retrain on everything. Needs the RESPIN manifests (docs/DATA.md) and HF_TOKEN in .env.
#   bash scripts/run_respin_vaani_pipeline.sh                 # PL_HOURS=50 FREEZE=12 BS=32 by default
set -eo pipefail
P=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$P"
source .venv/bin/activate
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
set -a; source .env; set +a
export BS=${BS:-32} ACC=${ACC:-1} FREEZE=${FREEZE:-12}
S=manifests/src

best_ckpt() {   # lowest val_wer checkpoint of a run
  ls "$P/exp/$1/checkpoints/"*val_wer=*.ckpt | grep -v -- -last | sort -t= -k2 -g | head -1
}

# 1. Vaani human-labelled splits (test + validation first, so train can exclude them)
for split in test validation train; do
  [ -s $S/vaani_$split.json ] || python scripts/download_vaani_split.py --out "$P" --split $split ||
    { [ $split = validation ] && echo "no validation split - a dev set will be carved from vaani_train"; }
done

# 2. stage 1: RESPIN + Vaani human labels
python scripts/make_train_mix.py --src $S --out manifests --vaani vaani_train.json
TRAIN=$P/manifests/train_respin_vaani.json VAL=$P/manifests/val_respin_vaani.json NAME=stage1_respin_vaani \
  bash scripts/run_finetune.sh full
C1=$(best_ckpt stage1_respin_vaani)

# 3. pseudo-label untranscribed Vaani with the stage-1 model
python scripts/vaani_pseudo_label.py --out "$P" --model "$P/exp/stage1_respin_vaani/checkpoints/stage1_respin_vaani.nemo" \
  --ckpt "$C1" --target_hours ${PL_HOURS:-50}

# 4. stage 2: RESPIN + Vaani human + pseudo labels
python scripts/make_train_mix.py --src $S --out manifests --vaani vaani_train.json vaani_pl.json
TRAIN=$P/manifests/train_respin_vaani.json VAL=$P/manifests/val_respin_vaani.json NAME=stage2_respin_vaani_pl \
  bash scripts/run_finetune.sh full
echo "best stage-2 checkpoint: $(best_ckpt stage2_respin_vaani_pl)"
echo "PIPELINE_DONE $(date)"
