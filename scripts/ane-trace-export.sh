#!/bin/sh
# Read-only export of an EXISTING Instruments trace (Agent 09).
#
# This script never records a trace, never elevates privileges (no sudo),
# never runs a benchmark, and never writes inside a git repository.
# Default mode exports only the table of contents (--toc).  Table rows for
# ane-hw-intervals / CoreAIProfile (run 1) are exported only with the
# explicit --with-tables flag, mirroring ANE-VERIFICATION.md.  Row exports
# are trace-derived content: keep OUTPUT_DIR outside git (it also refuses
# any path inside the current repository) and treat the XML as local
# evidence, never commit it.
#
# Usage:
#   scripts/ane-trace-export.sh TRACE.trace OUTPUT_DIR [--toc|--with-tables]
#   scripts/ane-trace-export.sh --help
#
# Exit codes: 0 = all requested exports succeeded, 1 = an export tool or
# precondition failed, 2 = usage/refusal.  Per-file row counts for table
# exports are printed (counts only; rows are not printed).

set -eu

prog=$(basename "$0")

usage() {
    echo "Usage: $prog TRACE.trace OUTPUT_DIR [--toc|--with-tables]" >&2
    echo "  --toc          export table of contents only (default)" >&2
    echo "  --with-tables  also export run-1 ane-hw-intervals + CoreAIProfile XML" >&2
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    usage
    exit 2
fi

trace=$1
out_dir=$2
mode=${3:---toc}

case "$mode" in
    --toc|--with-tables) ;;
    *) echo "$prog: unknown mode '$mode'" >&2; usage; exit 2 ;;
esac

if [ ! -d "$trace" ]; then
    echo "$prog: trace bundle not found: $trace" >&2
    exit 2
fi

# Resolve symlinks and '..' before checking containment. Also inspect the
# destination's nearest existing ancestor: it may be a third repository,
# unrelated to either the trace or the current working directory.
trace_repo=$(git -C "$(dirname "$trace")" rev-parse --show-toplevel 2>/dev/null || true)
cwd_repo=$(git rev-parse --show-toplevel 2>/dev/null || true)
if ! command -v python3 >/dev/null 2>&1; then
    echo "$prog: python3 is required to resolve the output path safely" >&2
    exit 1
fi
out_abs=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$out_dir")
ancestor=$out_abs
while [ ! -d "$ancestor" ]; do
    parent=$(dirname "$ancestor")
    [ "$parent" != "$ancestor" ] || break
    ancestor=$parent
done
out_repo=$(git -C "$ancestor" rev-parse --show-toplevel 2>/dev/null || true)
for repo_root in "$trace_repo" "$cwd_repo" "$out_repo"; do
    [ -n "$repo_root" ] || continue
    repo_root=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$repo_root")
    case "$out_abs/" in
        "$repo_root"/*)
            echo "$prog: refusing OUTPUT_DIR inside git repository: $repo_root" >&2
            echo "$prog: choose a local directory outside the repository" >&2
            exit 2 ;;
    esac
done
out_dir=$out_abs

if ! command -v xcrun >/dev/null 2>&1; then
    echo "$prog: xcrun not found; export BLOCKED (no Xcode command line tools)" >&2
    exit 1
fi

mkdir -p "$out_dir"

# Refuse to overwrite any pre-existing export.
for f in toc ane-hw-intervals CoreAIProfile; do
    if [ -e "$out_dir/$f.xml" ]; then
        echo "$prog: refusing to overwrite existing $out_dir/$f.xml" >&2
        exit 2
    fi
done

status=0
run_export() {
    # $1 = label, $2 = --output path, $3.. = extra xctrace args
    label=$1; output=$2; shift 2
    echo "exporting $label -> $output"
    if ! xcrun xctrace export --input "$trace" "$@" --output "$output"; then
        echo "$prog: export FAILED/BLOCKED for $label (see xctrace message above)" >&2
        status=1
    fi
}

run_export "toc" "$out_dir/toc.xml" --toc

if [ "$mode" = "--with-tables" ]; then
    for schema in ane-hw-intervals CoreAIProfile; do
        xpath="/trace-toc/run[@number='1']/data/table[@schema='$schema']"
        run_export "$schema" "$out_dir/$schema.xml" --xpath "$xpath"
        if [ -f "$out_dir/$schema.xml" ]; then
            rows=$(grep -o '<row>' "$out_dir/$schema.xml" | wc -l | tr -d ' ')
            echo "$schema rows: $rows (counts only; see XML locally, do not commit)"
        fi
    done
fi

exit "$status"
