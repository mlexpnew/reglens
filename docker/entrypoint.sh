#!/bin/sh
# First start: discover, download and index SEBI documents into the /data volume.
# Later starts reuse it; the API keeps it current every REGLENS_REFRESH_HOURS.
set -e
# Hosts mount the data disk owned by root (Render does). Fix ownership once as root,
# then re-run this script as the unprivileged reglens user.
if [ "$(id -u)" = "0" ]; then
  mkdir -p /data
  chown -R reglens:reglens /data
  exec setpriv --reuid=reglens --regid=reglens --init-groups "$0" "$@"
fi
if [ "${REGLENS_FIRST_REFRESH:-}" = "background" ]; then
  # hosts with a start-up deadline (Render): serve at once; the in-app refresh
  # (REGLENS_REFRESH_HOURS > 0) builds the index and the agent comes up when it has data
  echo '{"level":"INFO","msg":"index will be built in the background"}'
elif [ ! -f "$REGLENS_DB" ] || [ ! -d "$REGLENS_CHROMA_DIR" ] || [ -z "$(ls -A "$REGLENS_CHROMA_DIR" 2>/dev/null)" ]; then
  echo '{"level":"INFO","msg":"first start: building the SEBI index"}'
  # seed documents only, so the server is up in minutes; the background refresh
  # (REGLENS_REFRESH_HOURS) then discovers and indexes everything newer
  reglens-refresh ${REGLENS_FIRST_REFRESH_ARGS:---no-discover} > /tmp/refresh_report.json
fi
exec "$@"
