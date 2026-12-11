#!/bin/sh
# Build the index once; later starts reuse the /data volume.
set -e
if [ ! -d "$REGLENS_CHROMA_DIR" ] || [ -z "$(ls -A "$REGLENS_CHROMA_DIR" 2>/dev/null)" ]; then
  echo '{"level":"INFO","msg":"index missing, ingesting SEBI circulars"}'
  python -m reglens.ingest.cli --download > /tmp/ingest_report.json
fi
exec "$@"
