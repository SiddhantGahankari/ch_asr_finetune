#!/usr/bin/env bash
# Fast IndicConformer-600M fine-tune on RESPIN (lower encoder frozen, bf16, 1x 48 GB GPU).
# usage:  bash scripts/run_finetune.sh trial     # 20 steps, 5 val batches - checks the pipeline
#         TRAIN=<manifest> VAL=<manifest> NAME=<run name> bash scripts/run_finetune.sh full   (other data)
#         bash scripts/run_finetune.sh full      # the real run (resumes automatically if restarted)
set -eo pipefail
MODE=${1:?trial or full}
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
source $PROJ/.venv/bin/activate
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
cd $PROJ/NeMo/examples/asr

COMMON=(
  init_from_nemo_model=$PROJ/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo
  +freeze_encoder_layers=${FREEZE:-12}
  model.tokenizer.update_tokenizer=false
  model.train_ds.manifest_filepath=${TRAIN:-$PROJ/manifests/src/respin_100h.json}
  +model.train_ds.return_language_id=true
  model.train_ds.batch_size=${BS:-16} model.train_ds.num_workers=8 model.train_ds.max_duration=20
  model.validation_ds.manifest_filepath=${VAL:-$PROJ/manifests/src/respin_dev.json}
  +model.validation_ds.return_language_id=true
  model.validation_ds.batch_size=32 model.validation_ds.num_workers=4
  model.optim.lr=1e-4 model.optim.sched.warmup_steps=500 model.optim.sched.min_lr=1e-6
  trainer.devices=1 trainer.strategy=auto trainer.precision=bf16-mixed
  trainer.accumulate_grad_batches=${ACC:-2} trainer.gradient_clip_val=1.0
  exp_manager.exp_dir=$PROJ/exp
)

mkdir -p $PROJ/logs
if [ "$MODE" = trial ]; then
  python finetune_fast.py "${COMMON[@]}" \
    trainer.max_steps=20 trainer.log_every_n_steps=5 \
    +trainer.limit_val_batches=5 trainer.val_check_interval=20 \
    exp_manager.name=trial exp_manager.create_checkpoint_callback=false \
    2>&1 | tee $PROJ/logs/trial_$(date +%m%d_%H%M).log
else
  python finetune_fast.py "${COMMON[@]}" \
    trainer.max_epochs=${EPOCHS:-8} trainer.val_check_interval=1.0 trainer.log_every_n_steps=50 \
    exp_manager.name=${NAME:-respin100h_fast} \
    exp_manager.resume_if_exists=true exp_manager.resume_ignore_no_checkpoint=true \
    exp_manager.checkpoint_callback_params.save_top_k=2 \
    2>&1 | tee -a $PROJ/logs/${NAME:-respin100h_fast}.log
fi
echo "RUN_FINISHED mode=$MODE exit=${PIPESTATUS[0]} $(date)"
