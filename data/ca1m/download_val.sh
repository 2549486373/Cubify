#!/usr/bin/env bash
# Download CA-1M val tars (resumable). Usage: bash download_val.sh
cd "$(dirname "$0")"
mkdir -p val
dl(){ u="$1"; f="val/$(basename "$u")"; expected=$(curl -sI --retry 5 "$u" | tr -d '\r' | awk -F': ' 'tolower($1)=="content-length"{print $2}');
  for attempt in 1 2 3 4 5; do
    have=$( [ -f "$f" ] && stat -c %s "$f" || echo 0 )
    [ "$have" = "$expected" ] && { echo "OK $f"; return 0; }
    curl -s --retry 5 --retry-delay 5 -C - -o "$f" "$u"
  done; echo "FAIL $f"; }
export -f dl
xargs -P 6 -I{} bash -c 'dl "$@"' _ {} < val_urls.txt > download_val.log 2>&1
echo "DONE: $(grep -c '^OK' download_val.log) ok, $(grep -c '^FAIL' download_val.log) failed"
