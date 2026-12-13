#!/bin/bash
# Download the first N_CHUNKS x CHUNK bytes of a Lichess monthly dump with parallel,
# resumable range requests (a single stream is throttled to a few MB/s and can stall).
#   bash scripts/download_lichess.sh 2022-01 data/raw/lichess_2022-01.part.pgn.zst
set -euo pipefail
MONTH=$1; OUT=$2; N_CHUNKS=${N_CHUNKS:-24}; CHUNK=${CHUNK:-250000000}; PAR=${PAR:-4}
URL=https://database.lichess.org/standard/lichess_db_standard_rated_${MONTH}.pgn.zst
DIR=$(dirname "$OUT")/chunks_$MONTH; mkdir -p "$DIR"
fetch() {
  i=$1; start=$((i * CHUNK)); end=$((start + CHUNK - 1)); f="$DIR/part_$(printf %03d $i)"
  for attempt in $(seq 1 30); do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ "$have" -ge "$CHUNK" ] && return 0
    # -f: never append an HTTP error page to the chunk
    curl -sf --max-time 900 --speed-limit 100000 --speed-time 60 \
      -r $((start + have))-$end "$URL" >> "$f" || sleep $((attempt * 10))
  done
  echo "chunk $i failed" >&2; return 1
}
export -f fetch; export URL CHUNK DIR
seq 0 $((N_CHUNKS - 1)) | xargs -P "$PAR" -I{} bash -c 'fetch {}'
cat "$DIR"/part_* > "$OUT"
ls -la "$OUT"
