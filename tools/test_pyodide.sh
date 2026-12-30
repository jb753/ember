#!/bin/bash
# Run the tests in Pyodide: the test-command of cibuildwheel, whose `python` is Pyodide's
#
# A process to each file, as there can be no pytest-xdist: Pyodide has no processes.
# JOBS is how many at once, by default one to a core.
set -uo pipefail

TESTS=$(realpath "$(dirname "$0")/../tests")
LOGS=$(mktemp -d)
export LOGS

run_file() {
    log="$LOGS/$(basename "$1").log"
    if python -m pytest "$1" -q --tb=short -rfE -p no:cacheprovider > "$log" 2>&1; then
        echo "ok      $(basename "$1"): $(tail -1 "$log")"
    else
        echo "FAILED  $(basename "$1")"
        exit 1
    fi
}
export -f run_file

if ! ls "$TESTS"/test_*.py | xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'run_file {}'; then
    for log in "$LOGS"/*.log; do
        grep -qE '^[0-9]+ passed' "$log" && ! grep -qE '[0-9]+ (failed|error)' "$log" && continue
        echo "::group::$(basename "$log")"
        tail -n 150 "$log"
        echo "::endgroup::"
    done
    exit 1
fi
