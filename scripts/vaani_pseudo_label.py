#!/usr/bin/env python3
"""
Pseudo-label untranscribed Vaani Chhattisgarhi audio (ARTPARK-IISc/Vaani) with ARTPARK's SraVaani-1.0 as the teacher,
keeping only confident, well-formed transcripts. Stops once --target_hours of kept audio is reached. Resumable.

  set -a; source .env; set +a          # HF_TOKEN; accept the terms of ARTPARK-IISc/Vaani and ARTPARK-IISc/SraVaani-1.0
  python scripts/vaani_pseudo_label.py --out . --target_hours 50

Teacher: SraVaani-1.0 (FastConformer, TDT decoder), downloaded to --sravaani_dir and loaded from that local folder
(transformers remote code shipped with the model). Decoding is greedy; for every emitted token the softmax
probability of the chosen token is recorded, and a clip's confidence is the mean over its tokens.

Skips: rows whose state is not Chhattisgarh (--states), rows that are in the transcribed subset
(isTranscriptionAvailable=Yes, which includes the Vaani test split), clips already in any manifest in
manifests/src/vaani_*.json or in --exclude_csv (same pair_id = 'hne_' + sha256(audio bytes)[:16]), clips outside 1-20 s.
Keeps a clip when its confidence >= --min_conf, the normalized text is Devanagari-only, has >= --min_words words,
4-25 chars/s and no repeat loop. Look at the "conf" field in vaani_pl.json to tune --min_conf.

Writes:
  <out>/audio16k/vaani_pl/<pair_id>.wav          kept clips only
  <out>/manifests/src/vaani_pl.json              NeMo manifest (lang "hi", source "vaani_pl", conf)
  <out>/manifests/src/vaani_pl_state.json        processed shards + running totals (resume)
Each shard's parquet is deleted after processing (re-downloadable).
"""
import argparse, csv, glob, hashlib, io, json, os, random, sys

import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaani_to_nemo import normalize, DEV_RE, LOOP_RE

REPO = "ARTPARK-IISc/Vaani"
TEACHER = "ARTPARK-IISc/SraVaani-1.0"


def load_teacher(model_dir, token):
    from transformers import AutoModel
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        snapshot_download(TEACHER, local_dir=model_dir, token=token)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModel.from_pretrained(os.path.abspath(model_dir), trust_remote_code=True).to(dev).eval()
    m._ensure_loaded()
    return m


@torch.no_grad()
def greedy_with_conf(m, enc_out, T):
    """Greedy TDT decoding of one utterance (same algorithm as the model's own), plus per-token probabilities."""
    cfg, dev = m.config, m._anchor.device
    nd, blank, durs = cfg.num_durations, cfg.blank_id, cfg.durations
    h = torch.zeros(cfg.pred_rnn_layers, 1, cfg.pred_hidden, device=dev, dtype=m._io_dtype)
    c = torch.zeros_like(h)
    last, toks, probs = blank, [], []
    tlen = torch.ones(1, dtype=torch.int32, device=dev)
    t = 0
    while t < T:
        f = enc_out.narrow(2, t, 1)
        added, need = 0, True
        while need and added < cfg.max_symbols:
            tgt = torch.tensor([[last]], dtype=torch.int32, device=dev)
            logits, _, h2, c2 = m.decoder_joint(f, tgt, tlen, h, c)
            logits = logits[0, 0, 0].float()
            tok_p = torch.softmax(logits[:-nd], dim=-1)
            k = int(tok_p.argmax().item())
            skip = durs[int(logits[-nd:].argmax().item())]
            if k != blank:
                toks.append(k); probs.append(float(tok_p[k])); h, c, last = h2, c2, k
            added += 1; t += skip; need = (skip == 0)
        if added == cfg.max_symbols:
            t += 1
    return toks, probs


@torch.no_grad()
def transcribe_with_conf(m, wavs, batch_size):
    sp = m._get_tokenizer()
    pad_value = float(m._p["pad_value"])
    out = []
    for s in range(0, len(wavs), batch_size):
        feats, lens = [], []
        for w in wavs[s:s + batch_size]:
            f, sl = m.extract_features(torch.as_tensor(w).unsqueeze(0), torch.tensor([len(w)]))
            feats.append(f[0]); lens.append(int(sl[0]))
        x = torch.full((len(feats), feats[0].shape[0], max(t.shape[1] for t in feats)), pad_value,
                       dtype=feats[0].dtype, device=feats[0].device)
        for i, t in enumerate(feats):
            x[i, :, :t.shape[1]] = t
        enc = m.forward(x, torch.tensor(lens, device=x.device))
        for i in range(len(feats)):
            toks, probs = greedy_with_conf(m, enc.last_hidden_state[i:i + 1], int(enc.encoder_lengths[i]))
            out.append((sp.decode(toks), sum(probs) / len(probs) if probs else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="project root")
    ap.add_argument("--sravaani_dir", default=None, help="default <out>/models/sravaani")
    ap.add_argument("--target_hours", type=float, default=50)
    ap.add_argument("--states", default="Chhattisgarh", help="comma list; empty = all")
    ap.add_argument("--min_conf", type=float, default=0.85, help="minimum mean token probability")
    ap.add_argument("--min_words", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--exclude_csv", nargs="*", default=[], help="CSVs with a pair_id column to skip")
    a = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN not set (source .env first)")
    states = {s.strip() for s in a.states.split(",") if s.strip()}
    raw_dir = os.path.join(a.out, "raw", "vaani_full")
    wav_dir = os.path.join(a.out, "audio16k", "vaani_pl")
    man_dir = os.path.join(a.out, "manifests", "src")
    for d in (raw_dir, wav_dir, man_dir):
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
    m = load_teacher(a.sravaani_dir or os.path.join(a.out, "models", "sravaani"), token)

    for shard in shards:
        if state["kept_h"] >= a.target_hours:
            break
        if shard in state["done"]:
            continue
        local = hf_hub_download(REPO, shard, repo_type="dataset", token=token, local_dir=raw_dir)
        pf = pq.ParquetFile(local)
        cand = []                                # (pid, wav, dur, district, speaker)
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
                exclude.add(pid)
                spk = r.get("speakerID")
                cand.append((pid, wav, dur, r.get("district"), None if spk in (None, "NA") else str(spk)))

        kept_h, kept_n = 0.0, 0
        if cand:
            hyps = transcribe_with_conf(m, [c[1] for c in cand], a.batch_size)
            with open(man_path, "a", encoding="utf-8") as out:
                for (pid, wav, dur, dist, spk), (raw, conf) in zip(cand, hyps):
                    text = normalize(raw)
                    ok = (conf >= a.min_conf and bool(text) and DEV_RE.match(text) and not LOOP_RE.search(text)
                          and len(text.split()) >= a.min_words and 4 <= len(text.replace(" ", "")) / dur <= 25)
                    if not ok:
                        continue
                    path = os.path.abspath(os.path.join(wav_dir, pid + ".wav"))
                    sf.write(path, wav, 16000, subtype="PCM_16")
                    out.write(json.dumps({"audio_filepath": path, "duration": round(dur, 3), "text": text,
                                          "lang": "hi", "source": "vaani_pl", "pair_id": pid,
                                          "region": dist, "speaker_id": spk, "conf": round(conf, 4)},
                                         ensure_ascii=False) + "\n")
                    kept_h += dur / 3600
                    kept_n += 1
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
