# Chhattisgarhi ASR: fine-tuning IndicConformer-600M with NeMo

Fine-tuning AI4Bharat's **IndicConformer-600M multilingual** model (hybrid RNNT + CTC, multi-softmax) for
**Chhattisgarhi** speech recognition, on RESPIN read speech plus spontaneous Vaani speech. Chhattisgarhi has no
language head of its own, so it is routed through the model's Hindi (`hi`) head.

The recipe is built for a single 48 GB GPU. The preprocessor, the subsampling block and the lower Conformer layers are
frozen, and training runs in bf16. One run on 124 h takes about 1.6 h.

## Results

WER / CER (%), greedy decoding, same text normalization and [jiwer](https://github.com/jitsi/jiwer) scoring for every
model.

| Model | Training data | RESPIN test (2,234 utts) | Vaani test (2,030 clips, 3.24 h) |
|---|---|---|---|
| IndicConformer-600M, no fine-tuning (RNNT) | - | 57.38 / 19.96 | 52.29 / 22.35 |
| IndicConformer-600M, no fine-tuning (CTC) | - | 55.90 / 18.29 | 53.56 / 21.71 |
| Fine-tuned, freeze 12/24 layers (RNNT) | RESPIN 100 h | 10.80 / 3.45 | 47.40 / 19.27 |
| Fine-tuned, freeze 12/24 layers (RNNT) | RESPIN 100 h + Vaani 24 h¹ | 10.49 / 3.03 | 32.73 / 12.67 |
| Fine-tuned, freeze 12/24 layers (CTC) | RESPIN 100 h + Vaani 24 h¹ | 10.96 / 3.03 | 34.35 / 12.98 |
| Fine-tuned, freeze 6/24 layers (RNNT) | RESPIN 100 h + Vaani 24 h¹ | **9.93** / 2.86 | 32.82 / 12.76 |
| Fine-tuned, freeze 6/24 layers (CTC) | RESPIN 100 h + Vaani 24 h¹ | 10.69 / 2.95 | 34.45 / 12.99 |
| **Fine-tuned, freeze 12/24 layers (RNNT)** | RESPIN 100 h + Vaani 24 h¹ + Vaani pseudo 51 h² | 10.00 / **2.83** | **32.18** / 12.39 |
| Fine-tuned, freeze 12/24 layers (CTC) | RESPIN 100 h + Vaani 24 h¹ + Vaani pseudo 51 h² | 10.78 / 3.01 | 33.01 / 12.53 |
| [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) (430M, reference) | - | 12.80 / 3.71 | 32.49 / **12.27** |

¹ 10.9 h human-transcribed + 13.3 h pseudo-labelled Vaani clips from our own labelling pipeline. The public recipe
below builds the same kind of set: the `train` split of `Vaani-transcription-part` plus confidence-filtered
SraVaani-1.0 pseudo labels on untranscribed Vaani audio.

² 50.8 h of untranscribed `ARTPARK-IISc/Vaani` audio (Chhattisgarh districts), labelled by the RESPIN + Vaani 24 h
model. A clip was kept when its RNNT and CTC transcripts differed by at most 10% of words, which kept 50% of the 101 h
seen. The public recipe uses SraVaani-1.0 as the teacher instead (see [docs/DATA.md](docs/DATA.md)).

- **RESPIN test**: the full official Chhattisgarhi test split, with no utterances filtered out.
- **Vaani test**: the Chhattisgarhi `test` split of `ARTPARK-IISc/Vaani-transcription-part`. Vaani transcripts put
  English glosses in braces (`स्कूल {school}`), and these are removed, keeping the spoken word. Acronym underscores
  (`ए_सी`) become spaces.
- **SraVaani-1.0 comparison**: it was run on the same clips here, so the comparison is direct. Its paper's own Vaani set
  (1.48 h) is not published. SraVaani was trained on Vaani data, so it may have seen some of these test clips.
- **Best model**: freeze 12/24, trained on 175 h (8 epochs, batch size 32, about 18 min per epoch on one 48 GB GPU).
  The extra 51 h of pseudo-labelled Vaani lowered Vaani WER from 32.73 to 32.18 and RESPIN WER from 10.49 to 10.00.
- **Unfreezing more layers** (freeze 6/24) helped RESPIN (10.49 → 9.93) but not Vaani (32.73 → 32.82), and each epoch
  took about 20% longer. Freeze 12/24 is the default.

## How it works

1. **Data.**
   - [RESPIN](https://spiredatasets.ee.iisc.ac.in/respincorpus): read speech. The training set is a ~100 h subset,
     balanced across dialect and domain, with at most 20 minutes per speaker. Any sentence that appears in dev or test
     is removed from training.
   - **Vaani**: spontaneous, image-prompted speech, in two parts.
     - **Human-transcribed**: the `train` split of `ARTPARK-IISc/Vaani-transcription-part`.
     - **Pseudo-labelled**: untranscribed `ARTPARK-IISc/Vaani` audio. It is transcribed by
       [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) as the teacher, and a clip is kept only when
       the teacher is confident (mean token probability) and the text passes the normalization filters.
   - Every Vaani clip that is also in the Vaani test or validation set is removed from training, matched by audio
     hash.
2. **Text normalization** is the same in every script:
   - NFC, with zero-width characters removed;
   - `<tags>`, `[events]` and `{glosses}` removed;
   - punctuation, including the danda, removed;
   - clips kept only if they are Devanagari-only, 1–20 s long, 4–25 characters per second, and free of repeated-word
     loops.
3. **Fine-tuning** ([`scripts/finetune_fast.py`](scripts/finetune_fast.py)) is NeMo's `speech_to_text_finetune.py`
   plus `+freeze_encoder_layers=N`.
   - The original 22-language tokenizer is kept (`update_tokenizer=false`).
   - Batches carry language IDs (`return_language_id=true`), so the `hi` head is trained.
4. **Evaluation**:
   - [`scripts/eval_wer.py`](scripts/eval_wer.py) scores IndicConformer checkpoints. `--ckpt` loads the best epoch's
     weights into the `.nemo` file.
   - [`scripts/eval_sravaani.py`](scripts/eval_sravaani.py) scores SraVaani on the same manifests.

## Repository layout

```
scripts/
  download_respin.sh             download + checksum + extract the RESPIN archives (signed links in urls.txt)
  make_respin_manifests.py       RESPIN meta json -> NeMo manifests (100 h train subset, dev, test)
  make_respin_test_official.py   full official RESPIN test split as a manifest (no filtering)
  download_vaani_split.py        Vaani test / validation / train split from HF -> 16 kHz wavs + manifest
  vaani_to_nemo.py               text normalization + (optional) your own Vaani labelling CSV -> manifests
  vaani_pseudo_label.py          pseudo-label untranscribed Vaani audio with SraVaani-1.0
  make_train_mix.py              RESPIN + Vaani -> train_respin_vaani.json / val_respin_vaani.json
  finetune_fast.py               fine-tuning entry point (lower-encoder freezing)
  run_finetune.sh                trial / full training run with all overrides
  run_respin_vaani_pipeline.sh   Vaani splits -> SraVaani pseudo labels -> train, end to end
  eval_wer.py                    WER/CER of a NeMo model on a manifest (CTC or RNNT)
  eval_sravaani.py               WER/CER of SraVaani-1.0 on a manifest
patches/nemo_rnnt_bf16.patch     lets NeMo's numba RNNT loss accept bf16
requirements/constraints.txt     version pins that make NeMo 1.23 (AI4Bharat fork) work
docs/SETUP.md                    environment setup and the fixes it needed
docs/DATA.md                     where each dataset comes from and how to rebuild it
```

## Quick start

See [docs/SETUP.md](docs/SETUP.md) for the environment and [docs/DATA.md](docs/DATA.md) for the data. Once both are
in place, run everything from the repository root:

```bash
source .venv/bin/activate

# RESPIN
bash scripts/download_respin.sh data/urls.txt raw/respin
python scripts/make_respin_manifests.py --help          # writes manifests/src/respin_*.json

# Vaani human-transcribed splits (gated dataset: HF_TOKEN in .env, see docs/DATA.md)
set -a; source .env; set +a
for s in test validation train; do python scripts/download_vaani_split.py --out . --split $s; done

# train on RESPIN + Vaani
python scripts/make_train_mix.py --src manifests/src --out manifests --vaani vaani_train.json
BS=32 ACC=1 TRAIN=$PWD/manifests/train_respin_vaani.json VAL=$PWD/manifests/val_respin_vaani.json \
  NAME=respin_vaani_fast bash scripts/run_finetune.sh full

# evaluate the best checkpoint
python scripts/eval_wer.py --model exp/respin_vaani_fast/checkpoints/respin_vaani_fast.nemo \
  --ckpt "exp/respin_vaani_fast/checkpoints/<best>.ckpt" \
  --manifest manifests/src/vaani_test.json --decoder rnnt --out preds/vaani_test_rnnt.json
```

Or run everything, including SraVaani pseudo-labelling, with
`bash scripts/run_respin_vaani_pipeline.sh`.

`run_finetune.sh` settings:

- `bash scripts/run_finetune.sh trial` does 20 steps to check that the pipeline works.
- `full` is the real run, and it resumes automatically if restarted.
- Environment overrides: `FREEZE` (default 12), `BS` (16), `ACC` (2), `EPOCHS` (8), `TRAIN`, `VAL` and `NAME`.

## Acknowledgements

- [AI4Bharat IndicConformer](https://github.com/AI4Bharat/IndicConformerASR) and their
  [NeMo fork](https://github.com/AI4Bharat/NeMo) (`nemo-v2` branch)
- [RESPIN corpus](https://spiredatasets.ee.iisc.ac.in/respincorpus), SPIRE Lab, IISc Bangalore
- [Vaani](https://vaani.iisc.ac.in/), ARTPARK & IISc Bangalore
- [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0), ARTPARK

The datasets and models keep their own licences and terms of use. This repository contains only code, no audio or
transcripts.

## License

Code: MIT, see [LICENSE](LICENSE).
