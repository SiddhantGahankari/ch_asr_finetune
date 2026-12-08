#!/usr/bin/env python3
"""
Faster fine-tuning for IndicConformer: same as NeMo's speech_to_text_finetune.py, plus
`+freeze_encoder_layers=N`, which freezes the feature extractor, the subsampling block and the
lowest N Conformer layers. Only the upper encoder layers, the decoder, the joint and the CTC head train.

Put this file in NeMo/examples/asr/ (next to speech_to_text_finetune.py, which it imports) and run
it exactly like speech_to_text_finetune.py, adding e.g. +freeze_encoder_layers=12.
"""
import pytorch_lightning as pl
from omegaconf import OmegaConf

from nemo.collections.asr.models import ASRModel
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager

from speech_to_text_finetune import check_vocabulary, get_base_model, setup_dataloaders


def freeze_lower_encoder(model, n_layers):
    for p in model.preprocessor.parameters():
        p.requires_grad = False
    for p in model.encoder.pre_encode.parameters():
        p.requires_grad = False
    total = len(model.encoder.layers)
    n_layers = min(n_layers, total)
    for layer in model.encoder.layers[:n_layers]:
        for p in layer.parameters():
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    allp = sum(p.numel() for p in model.parameters())
    logging.info(f"Froze pre-encoder + {n_layers}/{total} encoder layers. "
                 f"Trainable params: {trainable/1e6:.1f}M of {allp/1e6:.1f}M ({100*trainable/allp:.1f}%)")


@hydra_runner(config_path="conf/asr_finetune", config_name="speech_to_text_finetune")
def main(cfg):
    logging.info(f"Hydra config: {OmegaConf.to_yaml(cfg)}")
    trainer = pl.Trainer(**cfg.trainer)
    exp_manager(trainer, cfg.get("exp_manager", None))

    asr_model = get_base_model(trainer, cfg)
    asr_model = check_vocabulary(asr_model, cfg)
    asr_model = setup_dataloaders(asr_model, cfg)

    n = int(cfg.get("freeze_encoder_layers", 0))
    if n > 0:
        freeze_lower_encoder(asr_model, n)

    asr_model.setup_optimization(cfg.model.optim)   # after freezing, so frozen weights get no optimizer state
    if cfg.model.get("spec_augment") is not None:
        asr_model.spec_augment = ASRModel.from_config_dict(cfg.model.spec_augment)

    trainer.fit(asr_model)


if __name__ == "__main__":
    main()
