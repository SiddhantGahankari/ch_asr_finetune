#!/usr/bin/env bash
# End to end, from public data: Vaani human-transcribed splits -> pseudo-label untranscribed Vaani with SraVaani-1.0
# -> train on RESPIN + Vaani human + pseudo labels. Needs the RESPIN manifests (docs/DATA.md) and HF_TOKEN in .env.
#   bash scripts/run_respin_vaani_pipeline.sh            # PL_HOURS=50 MIN_CONF=0.85 FREEZE=12 BS=32 by default
set -eo pipefail
P=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$P"
source .venv/bin/activate
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
set -a; source .env; set +a
export BS=${BS:-32} ACC=${ACC:-1} FREEZE=${FREEZE:-12}
S=manifests/src

# 1. Vaani human-transcribed splits (test + validation first, so train can exclude them)
for split in test validation train; do
  [ -s $S/vaani_$split.json ] || python scripts/download_vaani_split.py --out "$P" --split $split ||
    { [ $split = validation ] && echo "no validation split - a dev set will be carved from vaani_train"; }
done

# 2. pseudo-label untranscribed Vaani with SraVaani-1.0
python scripts/vaani_pseudo_label.py --out "$P" --target_hours ${PL_HOURS:-50} --min_conf ${MIN_CONF:-0.85}

# 3. train on RESPIN + Vaani human + pseudo labels
python scripts/make_train_mix.py --src $S --out manifests --vaani vaani_train.json vaani_pl.json
TRAIN=$P/manifests/train_respin_vaani.json VAL=$P/manifests/val_respin_vaani.json NAME=${NAME:-respin_vaani_pl} \
  bash scripts/run_finetune.sh full
echo "PIPELINE_DONE $(date)"
