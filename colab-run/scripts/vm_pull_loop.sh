#!/bin/bash
# VM-side custody loop for the colab-run skill. Start it detached, once, before
# the keepalive takes the kernel. Every CR_PULL_INTERVAL seconds it archives
# CR_OUT into CR_PULL_DIR and appends one line to CR_PULL_LOG:
#   PULL <utc> <file> <sha256> bytes=<n> [final]
# Until CR_OUT exists it looks again every CR_PULL_STEP seconds. When
# CR_STATUS_FILE exists it writes one last archive marked "final" and ends.
# An archive is announced only if tar and gzip both report it whole. It keeps
# the newest CR_PULL_KEEP archives. It prints no file content.
#
#   CR_OUT            directory to archive (required)
#   CR_STATUS_FILE    file the job writes last (required)
#   CR_PULL_INTERVAL  seconds between archives (default 900)
#   CR_PULL_STEP      whole seconds between looks for CR_OUT and the status file (default 5)
#   CR_PULL_DIR       default /content/pulls
#   CR_PULL_LOG       default /content/pull.log
#   CR_PULL_KEEP      default 3
#   CR_PULL_EXTRA     optional file outside CR_OUT to include (the job's log)
set -u
: "${CR_OUT:?set CR_OUT}" "${CR_STATUS_FILE:?set CR_STATUS_FILE}"
INTERVAL=${CR_PULL_INTERVAL:-900}
STEP=${CR_PULL_STEP:-5}
DIR=${CR_PULL_DIR:-/content/pulls}
LOG=${CR_PULL_LOG:-/content/pull.log}
KEEP=${CR_PULL_KEEP:-3}
EXTRA=${CR_PULL_EXTRA:-}
LOCK="$DIR/.loop.lock"
mkdir -p "$DIR" "$(dirname "$LOG")" || exit 1
if ! mkdir "$LOCK" 2>/dev/null; then
  old=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then echo "REFUSED: a custody loop (pid $old) already runs for $DIR"; exit 1; fi
  if [ -z "$old" ]; then   # another loop may be between its mkdir and writing its pid
    sleep 2
    old=$(cat "$LOCK/pid" 2>/dev/null)
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then echo "REFUSED: a custody loop (pid $old) already runs for $DIR"; exit 1; fi
  fi
  echo "taking over a stale lock left by pid ${old:-unknown}"
  echo $$ > "$LOCK/pid"
  sleep 1   # two loops taking over at once: the last writer keeps the lock, the other leaves it alone
  [ "$(cat "$LOCK/pid" 2>/dev/null)" = "$$" ] || { echo "REFUSED: another custody loop took the lock for $DIR"; exit 1; }
else
  echo $$ > "$LOCK/pid"
fi
trap 'rm -rf "$LOCK"' EXIT
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
miss() { echo "SKIP $(date -u +%Y%m%dT%H%M%SZ) $1" >> "$LOG.err"; return 1; }
n=0
archive() {  # archive [final]: 0 only when a whole archive was announced
  local t name tmp rc digest err
  [ -d "$CR_OUT" ] || { miss "no $CR_OUT yet"; return 1; }
  n=$((n + 1))
  t=$(date -u +%Y%m%dT%H%M%SZ)
  name="pull-$t-$(printf '%06d' "$n").tar.gz"   # time, then counter: name order is age order, also after a restart
  tmp="$DIR/.$name.tmp"
  if [ -n "$EXTRA" ] && [ -f "$EXTRA" ]; then
    err=$(tar -czf "$tmp" -C "$(dirname "$CR_OUT")" "$(basename "$CR_OUT")" -C "$(dirname "$EXTRA")" "$(basename "$EXTRA")" 2>&1)
  else
    err=$(tar -czf "$tmp" -C "$(dirname "$CR_OUT")" "$(basename "$CR_OUT")" 2>&1)
  fi
  rc=$?   # GNU tar: 1 is "a file changed as it was read", still a whole archive; 2 is fatal
  if [ "$rc" -gt 1 ] || ! gzip -t "$tmp" 2>/dev/null; then
    err=$(printf '%s' "$err" | tr '\n' ' ' | cut -c1-200)
    rm -f "$tmp"
    miss "tar status $rc or a damaged archive${err:+: $err}"
    return 1
  fi
  digest=$(sha "$tmp")
  case "$digest" in *[!0-9a-f]*|'') rm -f "$tmp"; miss "no digest"; return 1 ;; esac
  [ "${#digest}" -eq 64 ] || { rm -f "$tmp"; miss "no digest"; return 1; }
  mv "$tmp" "$DIR/$name" || { miss "cannot place $name"; return 1; }
  echo "PULL $t $name $digest bytes=$(wc -c < "$DIR/$name" | tr -d ' ')${1:+ $1}" >> "$LOG"
  ls "$DIR" | grep '^pull-.*\.tar\.gz$' | sort -r | tail -n +$((KEEP + 1)) | while IFS= read -r old; do
    [ "$old" = "$name" ] || rm -f "$DIR/$old"
  done
  return 0
}
while true; do
  if [ -e "$CR_STATUS_FILE" ]; then
    for try in 1 2 3; do archive final && exit 0; sleep "$STEP"; done
    echo "FAILED $(date -u +%Y%m%dT%H%M%SZ) no final archive after three tries" >> "$LOG.err"
    exit 1
  fi
  if archive; then pause=$INTERVAL; else pause=$STEP; fi
  waited=0
  while [ "$waited" -lt "$pause" ] && [ ! -e "$CR_STATUS_FILE" ]; do
    sleep "$STEP"
    waited=$((waited + STEP))
  done
done
