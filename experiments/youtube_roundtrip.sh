#!/usr/bin/env bash
# Real-YouTube validation (manual upload step).
#
#   1. ./experiments/youtube_roundtrip.sh prepare            -> creates yt_test/reference.mp4
#   2. upload yt_test/reference.mp4 to YouTube (unlisted), wait for HD processing
#   3. ./experiments/youtube_roundtrip.sh check <video-url>  -> downloads every 1080p/720p/480p
#      video-only stream (H.264, VP9, AV1) with yt-dlp and decodes each one.
#
# Results are appended to yt_test/results.txt (one line per format: id, codec, resolution, outcome,
# raw byte error rate).  Requires yt-dlp in PATH.
set -euo pipefail
VA=${VA:-videoarchive}
DIR=yt_test
mkdir -p "$DIR"
case "${1:-}" in
  prepare)
    python3 -c "import os; open('$DIR/reference.bin','wb').write(os.urandom(${SIZE:-1000000}))"
    $VA encode "$DIR/reference.bin" -o "$DIR/reference.mp4" --profile "${PROFILE:-youtube-safe}"
    sha256sum "$DIR/reference.bin" | tee "$DIR/reference.sha256"
    ;;
  check)
    url=$2
    yt-dlp -F "$url" | tee "$DIR/formats.txt"
    for id in $(awk '/video only/ && /(1080|720|480)p/ {print $1}' "$DIR/formats.txt"); do
      line=$(grep -E "^$id " "$DIR/formats.txt")
      f="$DIR/yt_$id"
      yt-dlp -q -f "$id" -o "$f.%(ext)s" "$url"
      file=$(ls "$f".* | head -1)
      if out=$($VA decode "$file" -o "$DIR/out_$id.bin" 2>&1); then status=OK; else status=FAIL; fi
      ber=$(echo "$out" | grep -o "byte error rate [0-9.e+-]*" || true)
      echo "$id | $line | $status | $ber" | tee -a "$DIR/results.txt"
    done
    ;;
  *) echo "usage: $0 prepare | check <url>"; exit 1;;
esac
