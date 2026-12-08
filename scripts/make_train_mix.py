#!/usr/bin/env python3
"""
Combine RESPIN with Vaani manifests into one training manifest plus one validation manifest.

  python scripts/make_train_mix.py --src manifests/src --out manifests \
      --vaani vaani_train.json vaani_pl.json

train_respin_vaani.json = respin_100h + every --vaani manifest that exists,
                          minus every Vaani clip whose pair_id is in vaani_test.json or the Vaani dev set
val_respin_vaani.json   = respin_dev + Vaani dev set
  Vaani dev set = vaani_validation.json (official split) if it exists, otherwise --carve clips held out of the
  first --vaani manifest (should be a human-labelled one; fixed seed, saved as vaani_dev_carved.json).
"""
import argparse, json, os, random


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def hours(rows):
    return sum(r["duration"] for r in rows) / 3600


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the source manifests")
    ap.add_argument("--out", required=True)
    ap.add_argument("--respin", default="respin_100h.json")
    ap.add_argument("--respin_dev", default="respin_dev.json")
    ap.add_argument("--vaani", nargs="+", default=["vaani_train.json", "vaani_pl.json"],
                    help="Vaani training manifests; the first one should be human-labelled")
    ap.add_argument("--carve", type=int, default=400, help="clips to hold out if there is no vaani_validation.json")
    a = ap.parse_args()
    s = lambda n: os.path.join(a.src, n)

    respin, respin_dev = load(s(a.respin)), load(s(a.respin_dev))
    assert respin and respin_dev, f"missing {a.respin} / {a.respin_dev} in {a.src}"
    vaani = [(n, load(s(n))) for n in a.vaani]
    for n, rows in vaani:
        print(f"{n}: {'not found - skipped' if not rows else f'{len(rows)} clips, {hours(rows):.1f} h'}")
    vaani = [(n, rows) for n, rows in vaani if rows]

    test, vval = load(s("vaani_test.json")), load(s("vaani_validation.json"))
    held = {r["pair_id"] for r in test} | {r["pair_id"] for r in vval}
    removed = 0
    for i, (n, rows) in enumerate(vaani):
        keep = [r for r in rows if r["pair_id"] not in held]
        removed += len(rows) - len(keep)
        vaani[i] = (n, keep)
    print(f"removed {removed} Vaani training clips that are in vaani_test/vaani_validation")

    if vval:
        vdev, src = vval, "vaani_validation.json (official split)"
    elif vaani:
        n, rows = vaani[0]
        random.Random(0).shuffle(rows)
        vdev, vaani[0] = rows[: a.carve], (n, rows[a.carve:])
        dump(vdev, s("vaani_dev_carved.json"))
        src = f"{a.carve} clips carved out of {n} (vaani_dev_carved.json)"
    else:
        vdev, src = [], "none"

    train = respin + [r for _, rows in vaani for r in rows]
    val = respin_dev + vdev
    os.makedirs(a.out, exist_ok=True)
    dump(train, os.path.join(a.out, "train_respin_vaani.json"))
    dump(val, os.path.join(a.out, "val_respin_vaani.json"))

    parts = " + ".join([f"respin {hours(respin):.1f} h"] + [f"{n} {hours(r):.1f} h" for n, r in vaani])
    print(f"train: {parts} = {len(train)} clips, {hours(train):.1f} h")
    print(f"val:   respin_dev {hours(respin_dev):.2f} h + vaani {hours(vdev):.2f} h from {src} = {len(val)} clips")
    print(f"wrote {a.out}/train_respin_vaani.json, {a.out}/val_respin_vaani.json")


if __name__ == "__main__":
    main()
