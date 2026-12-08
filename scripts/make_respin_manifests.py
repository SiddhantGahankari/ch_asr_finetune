#!/usr/bin/env python3
"""
Turn RESPIN Chhattisgarhi metadata into NeMo manifests and pick a ~100 h training subset.

RESPIN ships one meta_<split>.json per split, e.g. meta_train_ch_small.json, meta_dev_ch.json:
  { "<utt_key>": {"wav_path": "D1/<spk>/....wav", "text": ..., "duration": 6.24,
                  "dialect": "D1", "domain": "Agriculture", "speaker_id": "21023", "lid": "ch", ...}, ... }

usage:
  python make_respin_manifests.py --root /data/asr/raw/respin/extracted --out /data/asr/manifests/src --hours 100

writes:
  respin_train_full.json   all usable clips from train_ch_small
  respin_100h.json         ~100 h, proportional per dialect x domain, max 20 min per speaker
  respin_dev.json, respin_test.json
"""
import argparse, collections, glob, json, os, random, re, unicodedata

DEV_RE = re.compile(r'^[ऀ-ॿ ]+$')


def normalize(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r'[​-‍﻿]', '', t)
    t = re.sub(r'<[^>]*>|\[[^\]]*\]|\{[^}]*\}', ' ', t)   # tags, [events], {english gloss}
    t = re.sub(r'[।॥|.,!?;:"\'“”‘’()\-–—…/_]', ' ', t)   # _ joins acronym letters: ए_सी -> ए सी
    return re.sub(r'\s+', ' ', t).strip()


def load(meta_path, split):
    base = os.path.dirname(meta_path)
    meta = json.load(open(meta_path, encoding="utf-8"))
    rows, drop = [], collections.Counter()
    for key, m in meta.items():
        wav = os.path.join(base, m["wav_path"])
        text = normalize(m.get("text", ""))
        dur = float(m.get("duration", 0))
        if not os.path.exists(wav):            drop["missing_wav"] += 1; continue
        if not text or not DEV_RE.match(text): drop["bad_text"] += 1; continue
        if not (1.0 <= dur <= 20.0):          drop["duration"] += 1; continue
        cps = len(text.replace(" ", "")) / dur
        if not (4 <= cps <= 25):               drop["chars_per_sec"] += 1; continue
        rows.append({"audio_filepath": wav, "duration": round(dur, 3), "text": text,
                     "lang": "hi",                       # route through IndicConformer's Hindi head
                     "source": f"respin_{split}", "utt_id": key,
                     "speaker_id": str(m.get("speaker_id", "_".join(key.split("_")[:5]))),
                     "region": m.get("dialect", "NA"), "domain": m.get("domain", "NA")})
    h = sum(r["duration"] for r in rows) / 3600
    print(f"{split:>6}: {os.path.basename(meta_path)} -> kept {len(rows)} ({h:.1f} h), dropped {dict(drop)}")
    return rows


def select(rows, hours, spk_cap_min, seed):
    random.seed(seed)
    total = sum(r["duration"] for r in rows)
    groups = collections.defaultdict(list)
    for r in rows: groups[(r["region"], r["domain"])].append(r)
    picked, spk_used = [], collections.Counter()
    for g, items in sorted(groups.items()):
        quota = hours * 3600 * sum(r["duration"] for r in items) / total
        random.shuffle(items); got = 0.0
        for r in items:
            if got >= quota: break
            if spk_used[r["speaker_id"]] + r["duration"] > spk_cap_min * 60: continue
            picked.append(r); spk_used[r["speaker_id"]] += r["duration"]; got += r["duration"]
    return picked, spk_used


def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summary(name, rows):
    by = collections.Counter()
    for r in rows: by[(r["region"], r["domain"])] += r["duration"] / 3600
    print(f"\n{name}: {sum(by.values()):.1f} h, {len({r['speaker_id'] for r in rows})} speakers")
    for k, v in sorted(by.items()): print(f"   {k[0]:>4} {k[1]:<12} {v:6.1f} h")


def find_meta(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not hits: raise SystemExit(f"no {pattern} under {root}")
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with the extracted RESPIN archives")
    ap.add_argument("--out", required=True, help="where to write manifests")
    ap.add_argument("--hours", type=float, default=100)
    ap.add_argument("--spk_cap_min", type=float, default=20, help="max minutes per speaker in the subset")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train = [r for p in find_meta(a.root, "meta_train_ch*.json") for r in load(p, "train")]
    dev   = [r for p in find_meta(a.root, "meta_dev_ch*.json")   for r in load(p, "dev")]
    try:
        test = [r for p in find_meta(a.root, "meta_test_ch*.json") for r in load(p, "test")]
    except SystemExit as e:
        print("WARNING:", e, "- test manifest not written (check the test archive's metadata name)"); test = []

    # safety: drop any training clip whose sentence also appears in dev/test (read speech re-uses prompts)
    held_text = {r["text"] for r in dev + test}
    n0 = len(train); train = [r for r in train if r["text"] not in held_text]
    print(f"removed {n0 - len(train)} train clips whose sentence is in dev/test")

    subset, spk = select(train, a.hours, a.spk_cap_min, a.seed)
    dump(os.path.join(a.out, "respin_train_full.json"), train)
    dump(os.path.join(a.out, "respin_100h.json"), subset)
    dump(os.path.join(a.out, "respin_dev.json"), dev)
    if test: dump(os.path.join(a.out, "respin_test.json"), test)

    summary("respin_train_full", train)
    summary(f"respin_100h (target {a.hours} h, cap {a.spk_cap_min} min/speaker)", subset)
