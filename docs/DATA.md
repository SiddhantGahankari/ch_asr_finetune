# Data

Everything below is created under the repository root and git-ignored: `raw/`, `audio16k/`, `manifests/`, `exp/`,
`preds/`, `logs/`.

All manifests use the NeMo JSON-lines format, one object per line:

```json
{"audio_filepath": "/abs/path/clip.wav", "duration": 5.13, "text": "normalized transcript", "lang": "hi", "source": "vaani_train", "pair_id": "hne_..."}
```

- `lang: "hi"` selects IndicConformer's Hindi head.
- Vaani clip IDs are `hne_` + the first 16 hex characters of the sha256 of the original audio bytes. This is how
  clips are de-duplicated against the test and dev sets.
- Extra fields are ignored by NeMo and are there for bookkeeping.

## RESPIN (read speech)

1. Request access at https://spiredatasets.ee.iisc.ac.in/respincorpus. Choose Chhattisgarhi: Small Train, Dev and Test.
2. Copy `data/urls.example.txt` to `data/urls.txt` and paste the signed download links into it, one per line.
   `data/urls.txt` is git-ignored; the links are personal and expire.
3. Download and convert:

   ```bash
   bash scripts/download_respin.sh data/urls.txt raw/respin
   python scripts/make_respin_manifests.py --help
   python scripts/make_respin_test_official.py raw/respin/extracted/IISc_RESPIN_test_ch/IISc_RESPIN_test_ch/meta_test_ch.json \
       manifests/src/respin_test_official.json
   ```

## Vaani, human-transcribed

These are the Chhattisgarhi splits of `ARTPARK-IISc/Vaani-transcription-part`.

1. Accept the dataset's terms on Hugging Face.
2. Copy `.env.example` to `.env` and add your token.
3. Download test and validation first, so that `train` can exclude their clips:

```bash
set -a; source .env; set +a
python scripts/download_vaani_split.py --out . --split test         # evaluation (about 3.2 h)
python scripts/download_vaani_split.py --out . --split validation   # checkpoint selection
python scripts/download_vaani_split.py --out . --split train        # human-labelled training data
```

Vaani transcripts mark English loanwords with a gloss in braces, `स्कूल {school}`. The glosses are removed and the
spoken Devanagari word is kept.

If the validation split is not accessible, `make_train_mix.py` holds out 400 `vaani_train` clips instead.

## Vaani, pseudo-labelled

`ARTPARK-IISc/Vaani` has about 139 untranscribed Chhattisgarhi parquet shards, about 4 h each.
`vaani_pseudo_label.py` works through them one shard at a time:

- **Keeps:** Chhattisgarh-state recordings only.
- **Skips:**
  - rows from the transcribed subset (which includes the test split);
  - clips already in any `manifests/src/vaani_*.json`;
  - clips in the CSVs given to `--exclude_csv`.
- **Teacher:** [SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0). It is downloaded to
  `models/sravaani/` (gated: accept its terms first) and run with greedy decoding.
- **Confidence:** for each emitted token, the probability of the chosen token is recorded. A clip's confidence is the
  mean over its tokens.
- **Keeps** a clip when its confidence is at least `--min_conf` (default 0.85) and the normalized text passes the usual
  filters: Devanagari only, at least 3 words, 4–25 characters per second, no repeat loops.
- **Output:** each kept clip's confidence is saved as `conf` in `vaani_pl.json`. Look at its distribution after the
  first few shards and adjust `--min_conf` to trade hours against label quality.

```bash
python scripts/vaani_pseudo_label.py --out . --target_hours 50 --min_conf 0.85
```

The script can resume if interrupted, and it deletes each shard after processing it.

## Your own Vaani labelling pipeline (optional)

If you have Vaani clips that you labelled yourself, `vaani_to_nemo.py` converts them into `vaani_human.json` /
`vaani_pseudo.json`. Each clip needs a CSV row with `pair_id,transcript,audio_path,audio_sha256`, plus an optional CSV
listing the human-labelled rows. Pass those manifests to `make_train_mix.py --vaani ...`.

## End to end

`scripts/run_respin_vaani_pipeline.sh` runs the whole thing:

1. Downloads the Vaani splits.
2. Pseudo-labels `PL_HOURS` (default 50) hours of Vaani audio with SraVaani-1.0, keeping clips with confidence of at
   least `MIN_CONF` (default 0.85).
3. Trains on RESPIN + Vaani human labels + pseudo labels.
