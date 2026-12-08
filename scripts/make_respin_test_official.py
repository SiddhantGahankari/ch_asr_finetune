#!/usr/bin/env python3
"""Official RESPIN Chhattisgarhi test split, every utterance (no duration/cps/overlap filters), text normalized
the same way as training. usage: python make_respin_test_official.py <meta_test_ch.json> <out.json>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaani_to_nemo import normalize
meta, out = sys.argv[1], sys.argv[2]
base = os.path.dirname(os.path.abspath(meta))
n = skipped = 0
with open(out, "w", encoding="utf-8") as f:
    for uid, r in json.load(open(meta, encoding="utf-8")).items():
        text = normalize(r["text"])
        if not text:
            skipped += 1
            continue
        f.write(json.dumps({"audio_filepath": os.path.join(base, r["wav_path"]), "duration": r["duration"], "text": text,
                            "lang": "hi", "utt_id": uid, "dialect": r["dialect"], "domain": r["domain"]},
                           ensure_ascii=False) + "\n")
        n += 1
print(f"wrote {out}: {n} utterances ({skipped} with empty text skipped)")
