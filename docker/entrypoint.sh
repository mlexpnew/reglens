#!/bin/sh
# First start: discover, download and index SEBI documents into the /data volume.
# Later starts reuse it; the API keeps it current every REGLENS_REFRESH_HOURS.
set -e
if [ ! -f "$REGLENS_DB" ] || [ ! -d "$REGLENS_CHROMA_DIR" ] || [ -z "$(ls -A "$REGLENS_CHROMA_DIR" 2>/dev/null)" ]; then
  echo '{"level":"INFO","msg":"first start: building the SEBI index"}'
  # seed documents only, so the server is up in minutes; the background refresh
  # (REGLENS_REFRESH_HOURS) then discovers and indexes everything newer
  reglens-refresh ${REGLENS_FIRST_REFRESH_ARGS:---no-discover} > /tmp/refresh_report.json
fi
exec "$@"
