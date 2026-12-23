#!/bin/sh
# Lint, then run every test file at the same time. Fails if any part fails.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-.venv/bin/python}"
export STU_JOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1  # test files share the processor instead of competing
LOGS=$(mktemp -d)
"$PY" -m ruff check . --output-format concise || exit 1
pids=""
for file in tests/test_*.py; do
  "$PY" -m pytest -q -p no:cacheprovider --durations=3 "$file" > "$LOGS/$(basename "$file").log" 2>&1 &
  pids="$pids $!"
done
failed=0
for pid in $pids; do wait "$pid" || failed=1; done
for log in "$LOGS"/*.log; do echo "== $(basename "$log" .log)"; tail -40 "$log"; done
rm -r "$LOGS"
exit $failed
