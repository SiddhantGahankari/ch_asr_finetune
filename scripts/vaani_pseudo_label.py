#!/usr/bin/env python3
"""
Pseudo-label untranscribed Vaani Chhattisgarhi audio (ARTPARK-IISc/Vaani) with our fine-tuned IndicConformer and keep
only clips where its RNNT and CTC heads agree. Stops once --target_hours of kept audio is reached. Resumable.

  set -a; source .env; set +a          # HF_TOKEN with access to ARTPARK-IISc/Vaani
  python scripts/vaani_pseudo_label.py --out . \
      --model exp/respin_vaani_fast/checkpoints/respin_vaani_fast.nemo \
      --ckpt  "exp/respin_vaani_fast/checkpoints/respin_vaani_fast--val_wer=0.1468-epoch=5.ckpt" \
      --target_hours 50

Skips: rows whose state is not Chhattisgarh (--states), rows that are in the transcribed subset
(isTranscriptionAvailable=Yes, which includes the Vaani test split), clips already in any manifest in
manifests/src/vaani_*.json or in --exclude_csv (same pair_id = 'hne_' + sha256(audio bytes)[:16]), clips outside 1-20 s.
Keeps a clip when word-level disagreement between the RNNT and CTC transcripts is <= --max_disagree, the text is
Devanagari-only, has >= --min_words words, 4-25 chars/s and no repeat loop. The RNNT transcript is the label.

Writes:
  <out>/audio16k/vaani_pl/<pair_id>.wav          kept clips only
  <out>/manifests/src/vaani_pl.json              NeMo manifest (lang "hi", source "vaani_pl")
  <out>/manifests/src/vaani_pl_state.json        processed shards + running totals (resume)
Each shard's parquet is deleted after processing (re-downloadable).
"""
import argparse, csv, glob, hashlib, io, json, os, random, sys

import jiwer
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaani_to_nemo import normalize, DEV_RE, LOOP_RE

REPO = "ARTPARK-IISc/Vaani"


def load_model(path, ckpt):
    import nemo.collections.asr as nemo_asr
    m = nemo_asr.models.ASRModel.restore_from(path, map_location="cpu")
    if ckpt:
        m.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"], strict=True)
    return m.cuda().eval()


def transcribe(m, paths, decoder, bs):
    m.cur_decoder = decoder
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = m.transcribe(paths, batch_size=bs, language_id="hi")
    if isinstance(out, tuple):
        out = out[0]
    return [normalize(h if isinstance(h, str) else getattr(h, "text", str(h))) for h in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--target_hours", type=float, default=50)
    ap.add_argument("--states", default="Chhattisgarh", help="comma list; empty = all")
    ap.add_argument("--max_disagree", type=float, default=0.10)
    ap.add_argument("--min_words", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--exclude_csv", nargs="*", default=[], help="CSVs with a pair_id column to skip (e.g. your own Vaani set)")
    a = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN not set (source .env first)")
    states = {s.strip() for s in a.states.split(",") if s.strip()}
    raw_dir = os.path.join(a.out, "raw", "vaani_full")
    wav_dir = os.path.join(a.out, "audio16k", "vaani_pl")
    tmp_dir = os.path.join(a.out, "audio16k", "vaani_pl_tmp")
    man_dir = os.path.join(a.out, "manifests", "src")
    for d in (raw_dir, wav_dir, tmp_dir, man_dir):
        os.makedirs(d, exist_ok=True)
    man_path = os.path.join(man_dir, "vaani_pl.json")
    state_path = os.path.join(man_dir, "vaani_pl_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"done": [], "kept_h": 0.0, "seen_h": 0.0}

    exclude = set()
    for c in a.exclude_csv:
        exclude |= {r["pair_id"] for r in csv.DictReader(open(c, encoding="utf-8"))}
    for p in glob.glob(os.path.join(man_dir, "vaani_*.json")):      # test, validation, train, earlier pseudo labels
        exclude |= {json.loads(l)["pair_id"] for l in open(p, encoding="utf-8")}
    print(f"excluding {len(exclude)} known clips; resume state: {state['kept_h']:.2f} h kept, {len(state['done'])} shards done")

    shards = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset", token=token)
                    if f.startswith("audio/Chhattisgarhi/train-") and f.endswith(".parquet"))
    random.Random(0).shuffle(shards)             # spread across districts / speakers
    m = load_model(a.model, a.ckpt)

    for shard in shards:
        if state["kept_h"] >= a.target_hours:
            break
        if shard in state["done"]:
            continue
        local = hf_hub_download(REPO, shard, repo_type="dataset", token=token, local_dir=raw_dir)
        pf = pq.ParquetFile(local)
        cand = []                                # (pid, tmp_path, dur, district, speaker)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g).to_pylist():
                if states and r.get("state") not in states:
                    continue
                if str(r.get("isTranscriptionAvailable", "")).strip().lower() in ("yes", "true", "1"):
                    continue
                b = r["audio"]["bytes"] if isinstance(r["audio"], dict) else r["audio"]
                pid = "hne_" + hashlib.sha256(b).hexdigest()[:16]
                if pid in exclude:
                    continue
                wav, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                if sr != 16000:
                    import librosa
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                dur = len(wav) / 16000
                if not (1.0 <= dur <= 20.0):
                    continue
                p = os.path.join(tmp_dir, pid + ".wav")
                sf.write(p, wav, 16000, subtype="PCM_16")
                exclude.add(pid)
                spk = r.get("speakerID")
                cand.append((pid, p, dur, r.get("district"), None if spk in (None, "NA") else str(spk)))

        kept_h, kept_n = 0.0, 0
        if cand:
            paths = [c[1] for c in cand]
            rnnt = transcribe(m, paths, "rnnt", a.batch_size)
            ctc = transcribe(m, paths, "ctc", a.batch_size)
            with open(man_path, "a", encoding="utf-8") as out:
                for (pid, p, dur, dist, spk), t1, t2 in zip(cand, rnnt, ctc):
                    ok = bool(t1) and DEV_RE.match(t1) and not LOOP_RE.search(t1) and len(t1.split()) >= a.min_words
                    if ok:
                        dis = jiwer.wer(t1, t2) if t2 else 1.0
                        cps = len(t1.replace(" ", "")) / dur
                        ok = dis <= a.max_disagree and 4 <= cps <= 25
                    if ok:
                        final = os.path.join(wav_dir, pid + ".wav")
                        os.replace(p, final)
                        out.write(json.dumps({"audio_filepath": final, "duration": round(dur, 3), "text": t1,
                                              "lang": "hi", "source": "vaani_pl", "pair_id": pid,
                                              "region": dist, "speaker_id": spk, "rnnt_ctc_disagree": round(dis, 3)},
                                             ensure_ascii=False) + "\n")
                        kept_h += dur / 3600
                        kept_n += 1
                    else:
                        os.remove(p)
        seen_h = sum(c[2] for c in cand) / 3600
        state["done"].append(shard)
        state["kept_h"] += kept_h
        state["seen_h"] += seen_h
        json.dump(state, open(state_path, "w"), indent=1)
        os.remove(local)
        print(f"{shard}: candidates {len(cand)} ({seen_h:.2f} h) -> kept {kept_n} ({kept_h:.2f} h) | "
              f"total kept {state['kept_h']:.2f} h of {state['seen_h']:.2f} h seen", flush=True)

    print(f"PSEUDO_LABEL_DONE kept {state['kept_h']:.2f} h -> {man_path}")


if __name__ == "__main__":
    main()
