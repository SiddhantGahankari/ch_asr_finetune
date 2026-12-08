#!/usr/bin/env python3
"""
Convert a Vaani labelling-pipeline CSV (your own transcribed/pseudo-labelled Vaani clips) into NeMo manifests.
Also home of normalize(), the text normalization every other script imports.

Input  (pipeline_manifest.csv):   pair_id,transcript,audio_path,audio_sha256   (audio_path relative to the CSV)
Human-label list (baseline_pipeline_manifest.csv, same columns): the Vaani rows that have human transcripts.

Output (in --out):
  vaani_human.json    clips whose pair_id is in the human list   (text = human transcript by default)
  vaani_pseudo.json   all other clips (pseudo-labelled)
  vaani_dropped.tsv   every dropped clip with the reason

Each output line:
  {"audio_filepath": "/abs/path/hne_xxx.wav", "duration": 5.13, "text": "...", "lang": "hi",
   "source": "vaani_human", "pair_id": "hne_xxx", "audio_variant": "cleaned", "region": null, "speaker_id": null}

usage:
  python3 vaani_to_nemo.py \
      --manifest raw/vaani/pipeline/pipeline_manifest.csv \
      --human    raw/vaani/vaani_transcribed/baseline_pipeline_manifest.csv \
      --out      manifests/src

options:
  --text_from pipeline     use the pipeline transcript for human clips instead of the original human text
  --orig_audio_dir DIR     if DIR/<pair_id>.wav exists (original, uncleaned audio), point to it instead of the cleaned clip
"""
import argparse, collections, csv, json, os, re, unicodedata, wave

DEV_RE = re.compile(r'^[ऀ-ॿ ]+$')                # Devanagari + space only
LOOP_RE = re.compile(r'(\b\S+\b)( \1){3,}')                # same word 4+ times in a row


def normalize(t: str) -> str:                               # identical to make_respin_manifests.py
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r'[​-‍﻿]', '', t)
    t = re.sub(r'<[^>]*>|\[[^\]]*\]|\{[^}]*\}', ' ', t)   # tags, [events], {english gloss}
    t = re.sub(r'[।॥|.,!?;:"\'“”‘’()\-–—…/_]', ' ', t)   # _ joins acronym letters: ए_सी -> ए सी
    return re.sub(r'\s+', ' ', t).strip()


def wav_duration(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--human", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text_from", choices=["human", "pipeline"], default="human")
    ap.add_argument("--orig_audio_dir", default=None)
    ap.add_argument("--min_dur", type=float, default=1.0)
    ap.add_argument("--max_dur", type=float, default=20.0)
    a = ap.parse_args()

    base = os.path.dirname(os.path.abspath(a.manifest))
    human = {r["pair_id"]: r["transcript"] for r in csv.DictReader(open(a.human, encoding="utf-8"))}
    os.makedirs(a.out, exist_ok=True)

    outs = {k: open(os.path.join(a.out, f"vaani_{k}.json"), "w", encoding="utf-8") for k in ("human", "pseudo")}
    dropped = open(os.path.join(a.out, "vaani_dropped.tsv"), "w", encoding="utf-8")
    dropped.write("pair_id\treason\ttext\n")
    stats = {k: collections.Counter() for k in ("human", "pseudo")}
    hours = collections.Counter()
    text_changed = 0

    for r in csv.DictReader(open(a.manifest, encoding="utf-8")):
        pid = r["pair_id"]
        kind = "human" if pid in human else "pseudo"
        raw = human[pid] if (kind == "human" and a.text_from == "human") else r["transcript"]
        if kind == "human" and normalize(human[pid]) != normalize(r["transcript"]):
            text_changed += 1

        audio = os.path.join(base, r["audio_path"])
        variant = "cleaned"
        if a.orig_audio_dir:
            o = os.path.join(a.orig_audio_dir, f"{pid}.wav")
            if os.path.exists(o):
                audio, variant = os.path.abspath(o), "original"

        text = normalize(raw)
        reason = None
        if not os.path.exists(audio):
            reason = "missing_audio"
        elif not text or not DEV_RE.match(text):
            reason = "non_devanagari_or_empty"
        elif LOOP_RE.search(text):
            reason = "repeat_loop"
        if reason is None:
            dur = wav_duration(audio)
            cps = len(text.replace(" ", "")) / max(dur, 1e-3)
            if not (a.min_dur <= dur <= a.max_dur):
                reason = "duration"
            elif not (4 <= cps <= 25):
                reason = "chars_per_sec"
        if reason:
            stats[kind][reason] += 1
            dropped.write(f"{pid}\t{reason}\t{raw}\n")
            continue

        outs[kind].write(json.dumps({
            "audio_filepath": os.path.abspath(audio), "duration": round(dur, 3), "text": text,
            "lang": "hi",                       # IndicConformer multisoftmax: route through the Hindi head
            "source": f"vaani_{kind}", "pair_id": pid, "audio_variant": variant,
            "region": None, "speaker_id": None,  # fill later from Vaani metadata (needed for district split)
        }, ensure_ascii=False) + "\n")
        stats[kind]["kept"] += 1
        hours[kind] += dur / 3600

    for f in (*outs.values(), dropped):
        f.close()
    for k in ("human", "pseudo"):
        print(f"vaani_{k}: kept {stats[k]['kept']} clips, {hours[k]:.2f} h | dropped "
              f"{ {r: n for r, n in stats[k].items() if r != 'kept'} }")
    print(f"human clips whose pipeline transcript differs from the original human text: {text_changed}"
          f" (using {'human' if a.text_from == 'human' else 'pipeline'} text)")
    print(f"wrote {a.out}/vaani_human.json, vaani_pseudo.json, vaani_dropped.tsv")


if __name__ == "__main__":
    main()
