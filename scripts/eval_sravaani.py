#!/usr/bin/env python3
"""
Score ARTPARK SraVaani-1.0 on a NeMo manifest with exactly the same text normalization and jiwer scoring as
eval_wer.py, so its numbers sit next to ours.

  python scripts/eval_sravaani.py --model_dir models/sravaani --manifest manifests/src/vaani_test.json \
      --out preds/sravaani_vaani_test.json

The model files must already be in --model_dir (it is loaded from that local folder; nothing is fetched).
"""
import argparse, json, os, sys
import torch, jiwer
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vaani_to_nemo import normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    refs = [r["text"] for r in rows]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"torch_dtype": torch.float16} if a.fp16 else {}
    m = AutoModel.from_pretrained(os.path.abspath(a.model_dir), trust_remote_code=True, **kw).to(dev).eval()

    raw = m.transcribe([r["audio_filepath"] for r in rows], batch_size=a.batch_size)
    hyps = [normalize(h) for h in raw]

    wer, cer = jiwer.wer(refs, hyps) * 100, jiwer.cer(refs, hyps) * 100
    print(f"{os.path.basename(a.manifest)} | sravaani-1.0 | n={len(rows)} | WER {wer:.2f} | CER {cer:.2f}")
    for r, h in list(zip(refs, hyps))[:5]:
        print(f"  REF: {r}\n  HYP: {h}\n")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for row, h, rh in zip(rows, hyps, raw):
                f.write(json.dumps({**row, "pred_text": h, "pred_raw": rh}, ensure_ascii=False) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
