#!/usr/bin/env python3
"""
Download a Chhattisgarhi split of ARTPARK-IISc/Vaani-transcription-part (human transcripts) and turn it into
16 kHz mono WAVs + a NeMo manifest.

Auth: reads the Hugging Face token from HF_TOKEN (never printed or saved). The dataset is gated: accept its terms on
Hugging Face first. Once a split's parquet is downloaded it is reused, and no token is needed again.

    set -a; source .env; set +a
    python scripts/download_vaani_split.py --out . --split test         # evaluation set
    python scripts/download_vaani_split.py --out . --split validation   # dev set for checkpoint selection
    python scripts/download_vaani_split.py --out . --split train        # human-labelled training data

Writes:
  <out>/raw/vaani_<split>/audio/Chhattisgarhi/<split>-*.parquet   original download
  <out>/audio16k/vaani_<split>/<pair_id>.wav                       16 kHz mono 16-bit
  <out>/manifests/src/vaani_<split>.json                           NeMo manifest (lang "hi")
  <out>/manifests/src/vaani_<split>_dropped.tsv                    dropped rows + reason

For --split train, every clip that is also in vaani_test.json / vaani_validation.json (same audio hash) is dropped,
and the training filters (1-20 s, 4-25 chars/s) apply. Download test and validation first.
"""
import argparse, collections, glob, hashlib, io, json, os, sys

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaani_to_nemo import normalize, DEV_RE, LOOP_RE

REPO = "ARTPARK-IISc/Vaani-transcription-part"
TEXT_CANDIDATES = ["transcript", "transcription", "text", "sentence", "Transcription", "Transcript"]


def to_16k_mono(audio_bytes):
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav


def pick(cols, names):
    for n in names:
        if n in cols:
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="project root")
    ap.add_argument("--split", default="test", choices=["test", "validation", "train"])
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="manifests whose pair_ids are dropped (default for train: vaani_test.json vaani_validation.json)")
    ap.add_argument("--text_col", default=None)
    a = ap.parse_args()

    raw_dir = os.path.join(a.out, "raw", f"vaani_{a.split}")
    wav_dir = os.path.join(a.out, "audio16k", f"vaani_{a.split}")
    man_dir = os.path.join(a.out, "manifests", "src")
    for d in (raw_dir, wav_dir, man_dir):
        os.makedirs(d, exist_ok=True)

    token = os.environ.get("HF_TOKEN")
    local = sorted(glob.glob(os.path.join(raw_dir, "audio", "Chhattisgarhi", f"{a.split}-*.parquet")))
    if local:
        files = [os.path.relpath(f, raw_dir) for f in local]
    else:
        if not token:
            sys.exit("HF_TOKEN is not set. Put it in .env and run:  set -a; source .env; set +a")
        files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset", token=token)
                 if f.startswith(f"audio/Chhattisgarhi/{a.split}-") and f.endswith(".parquet")]
        if not files:
            sys.exit(f"no {a.split} parquet found for Chhattisgarhi in {REPO}")
    print(f"{len(files)} file(s): {files}")

    excl_files = a.exclude if a.exclude is not None else (
        [os.path.join(man_dir, "vaani_test.json"), os.path.join(man_dir, "vaani_validation.json")]
        if a.split == "train" else [])
    exclude = set()
    for p in excl_files:
        if os.path.exists(p):
            exclude |= {json.loads(l)["pair_id"] for l in open(p, encoding="utf-8")}
        elif a.split == "train":
            print(f"warning: {p} not found - its clips cannot be excluded from training")
    training = a.split == "train"
    min_d, max_d = (1.0, 20.0) if training else (0.5, 30.0)

    man_path = os.path.join(man_dir, f"vaani_{a.split}.json")
    out = open(man_path, "w", encoding="utf-8")
    dropped = open(os.path.join(man_dir, f"vaani_{a.split}_dropped.tsv"), "w", encoding="utf-8")
    dropped.write("pair_id\treason\ttext\n")
    stats, hours = collections.Counter(), 0.0
    regions = collections.Counter()

    for f in files:
        path = os.path.join(raw_dir, f)
        if not os.path.exists(path):
            path = hf_hub_download(REPO, f, repo_type="dataset", token=token, local_dir=raw_dir)
        pf = pq.ParquetFile(path)
        cols = pf.schema_arrow.names
        text_col = a.text_col or pick(cols, TEXT_CANDIDATES)
        reg_col = pick(cols, ["district", "District"])
        spk_col = pick(cols, ["speakerID", "speaker_id", "speakerId", "speaker"])
        print(f"{os.path.basename(path)}: {pf.metadata.num_rows} rows | text='{text_col}' region='{reg_col}'")
        if text_col is None:
            sys.exit(f"could not find the transcript column in {cols} - rerun with --text_col <name>")

        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g).to_pylist():
                b = r["audio"]["bytes"] if isinstance(r["audio"], dict) else r["audio"]
                pid = "hne_" + hashlib.sha256(b).hexdigest()[:16]
                raw_text = r.get(text_col) or ""
                text = normalize(str(raw_text))
                reason = None
                if pid in exclude:
                    reason = "in_eval_set"
                elif not text or not DEV_RE.match(text):
                    reason = "non_devanagari_or_empty"
                elif LOOP_RE.search(text):
                    reason = "repeat_loop"
                if reason is None:
                    wav = to_16k_mono(b)
                    dur = len(wav) / 16000
                    if not (min_d <= dur <= max_d):
                        reason = "duration"
                    elif training and not (4 <= len(text.replace(" ", "")) / dur <= 25):
                        reason = "chars_per_sec"
                if reason:
                    stats[reason] += 1
                    dropped.write(f"{pid}\t{reason}\t{raw_text}\n")
                    continue
                wpath = os.path.abspath(os.path.join(wav_dir, pid + ".wav"))
                if not os.path.exists(wpath):
                    sf.write(wpath, wav, 16000, subtype="PCM_16")
                reg = r.get(reg_col) if reg_col else None
                spk = r.get(spk_col) if spk_col else None
                out.write(json.dumps({"audio_filepath": wpath, "duration": round(dur, 3), "text": text, "lang": "hi",
                                      "source": f"vaani_{a.split}", "pair_id": pid, "region": reg,
                                      "speaker_id": None if spk in (None, "NA") else str(spk)},
                                     ensure_ascii=False) + "\n")
                stats["kept"] += 1
                hours += dur / 3600
                regions[reg] += 1

    out.close(); dropped.close()
    print(f"\nkept {stats['kept']} clips, {hours:.2f} h, {len(regions)} districts")
    print("dropped:", {k: v for k, v in stats.items() if k != "kept"} or "none")
    print("districts:", dict(regions.most_common()))
    print("wrote", man_path)


if __name__ == "__main__":
    main()
