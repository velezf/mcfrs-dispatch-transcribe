#!/usr/bin/env bash
# Prepare call audio the way the checkpoint we start from was trained (ADR 0013, decision 2):
# 16 kHz mono, the 300-3400 Hz speech band, notches at the three signalling tones, peak at
# -3 dB. The chain below is the one on that model's card; it is stated here and nowhere else.
#
#   infra/aws/prep-audio.sh SRC_DIR DST_DIR
#
# Every SRC_DIR/*.wav is written to DST_DIR under the same name. SRC_DIR is never changed.
# A file already in DST_DIR is skipped, so a rerun finishes an interrupted one. sox runs with
# -R, so the same input gives the same bytes. Only SRC_DIR itself is read, not its folders.
#
# Exit 0 all prepared; 1 a file failed (its output is removed) or SRC_DIR has no .wav;
# 2 bad usage; 3 no sox.
set -uo pipefail

CHAIN=(rate 16000 channels 1 sinc 300-3400 bandreject 1200 5q bandreject 1800 5q bandreject 1000 8q norm -3)

if [ $# -ne 2 ] || [ ! -d "$1" ]; then
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi
src=$(cd "$1" && pwd)
mkdir -p "$2" || exit 2
dst=$(cd "$2" && pwd)
if [ "$src" = "$dst" ]; then
  echo "SRC_DIR and DST_DIR are the same folder: the raw audio would be overwritten." >&2
  exit 2
fi
if ! command -v sox >/dev/null 2>&1; then
  echo "no sox command on PATH: nothing was prepared." >&2
  exit 3
fi

made=0 had=0 failed=0
for wav in "$src"/*.wav; do
  [ -e "$wav" ] || continue
  out="$dst/$(basename "$wav")"
  if [ -s "$out" ]; then
    had=$((had + 1))
    continue
  fi
  if sox -R "$wav" "$out.part.wav" "${CHAIN[@]}" && mv "$out.part.wav" "$out"; then
    made=$((made + 1))
  else
    rm -f "$out.part.wav" "$out"
    echo "failed: $(basename "$wav")" >&2
    failed=$((failed + 1))
  fi
done
echo "$made prepared, $had already there, $failed failed"
if [ $((made + had + failed)) -eq 0 ]; then
  echo "no .wav in $src: nothing to prepare. SRC_DIR is the folder that holds the recordings." >&2
  exit 1
fi
[ "$failed" -eq 0 ]
