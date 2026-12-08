#!/usr/bin/env bash
# Download + extract the RESPIN Chhattisgarhi archives you were sent after filling the form at
# https://spiredatasets.ee.iisc.ac.in/respincorpus  (Download tab -> Chhattisgarhi ->
# Small Train Set, Dev Set, Test Set).
#
# usage:  bash download_respin.sh urls.txt /data/asr/raw/respin
#   urls.txt = one download link per line (paste them from the email / download page).
#   Lines starting with # are ignored. Safe to re-run: finished files are skipped,
#   partial ones are resumed.
set -euo pipefail

URLS=${1:?give urls.txt}
OUT=${2:-/data/asr/raw/respin}
mkdir -p "$OUT/archives" "$OUT/extracted"

# 1) download (resumable)
grep -vE '^\s*(#|$)' "$URLS" | while read -r url; do
  fname=$(basename "${url%%\?*}")          # strip the signed-URL query string from the name
  echo ">> $fname"
  if command -v aria2c >/dev/null; then
    aria2c -c -x 8 -s 8 --auto-file-renaming=false -d "$OUT/archives" -o "$fname" "$url"
  else
    wget -c -O "$OUT/archives/$fname" "$url"
  fi
  # a failed/expired link leaves a tiny XML error file instead of an archive
  if [ "$(stat -c %s "$OUT/archives/$fname")" -lt 1000000 ]; then
    echo "!! $fname is suspiciously small - link probably expired:"; head -c 300 "$OUT/archives/$fname"; echo
    rm -f "$OUT/archives/$fname"; exit 1
  fi
done

# 2) verify checksums if the provider gave any (*.md5 / *.sha256 next to the archives)
cd "$OUT/archives"
for f in *.md5;    do [ -e "$f" ] && md5sum -c "$f";    done
for f in *.sha256; do [ -e "$f" ] && sha256sum -c "$f"; done

# 3) extract each archive into its own folder (skips ones already extracted)
for a in *; do
  case "$a" in
    *.tar.gz|*.tgz) d="${a%.t*gz}";  ;;
    *.tar)          d="${a%.tar}";   ;;
    *.zip)          d="${a%.zip}";   ;;
    *) continue ;;
  esac
  dest="$OUT/extracted/$d"
  [ -f "$dest/.done" ] && { echo "skip $a (already extracted)"; continue; }
  mkdir -p "$dest"
  echo "extracting $a -> $dest"
  case "$a" in
    *.zip) unzip -q -o "$a" -d "$dest" ;;
    *)     tar -xf "$a" -C "$dest" ;;
  esac
  touch "$dest/.done"
done

# 4) show what we got
echo; echo "metadata files found:"
find "$OUT/extracted" -name 'meta_*.json' -printf '  %p\n'
echo; echo "wav count:"; find "$OUT/extracted" -name '*.wav' | wc -l
du -sh "$OUT/extracted"
