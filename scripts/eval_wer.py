#!/usr/bin/env python3
"""
Transcribe a NeMo manifest with an IndicConformer (multisoftmax) model and report WER / CER.

usage:
  python eval_wer.py --model models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
                     --manifest manifests/src/respin_test.json --decoder rnnt --out preds/zeroshot_respin_test_rnnt.json
  --decoder ctc|rnnt   which head to decode with (run both)
  --lang hi            language head to use (must be one of the model's languages)
  --limit N            only the first N lines (quick look)
  --check_tokens       also count characters the model's tokenizer can't represent (<unk>) in the references
"""
import argparse, json, os, collections
import torch, jiwer
import nemo.collections.asr as nemo_asr


def as_text(h):
    if isinstance(h, str):
        return h
    return getattr(h, "text", str(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--decoder", choices=["ctc", "rnnt"], default="rnnt")
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check_tokens", action="store_true")
    ap.add_argument("--ckpt", default=None, help="Lightning .ckpt whose weights replace the .nemo's (e.g. the best epoch)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    refs = [r["text"] for r in rows]

    m = nemo_asr.models.ASRModel.restore_from(a.model, map_location="cpu")
    if a.ckpt:
        m.load_state_dict(torch.load(a.ckpt, map_location="cpu")["state_dict"], strict=True)
        print("loaded weights from", a.ckpt)
    m = m.cuda() if torch.cuda.is_available() else m
    m.eval()
    m.cur_decoder = a.decoder

    if a.check_tokens:
        unk_chars = collections.Counter()
        tok = m.tokenizer.tokenizers_dict[a.lang]
        unk = tok.unk_id
        for t in refs:
            for w in t.split():
                if unk in tok.text_to_ids(w):
                    for ch in w:
                        if unk in tok.text_to_ids(ch):
                            unk_chars[ch] += 1
        print("characters mapped to <unk>:", unk_chars.most_common(20) or "none")

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        out = m.transcribe([r["audio_filepath"] for r in rows], batch_size=a.batch_size, language_id=a.lang)
    if isinstance(out, tuple):          # RNNT returns (best, all)
        out = out[0]
    hyps = [as_text(h).strip() for h in out]

    wer = jiwer.wer(refs, hyps) * 100
    cer = jiwer.cer(refs, hyps) * 100
    print(f"{os.path.basename(a.manifest)} | {a.decoder} | n={len(rows)} | WER {wer:.2f} | CER {cer:.2f}")

    for r, h in list(zip(refs, hyps))[:5]:
        print(f"  REF: {r}\n  HYP: {h}\n")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for row, h in zip(rows, hyps):
                f.write(json.dumps({**row, "pred_text": h}, ensure_ascii=False) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
