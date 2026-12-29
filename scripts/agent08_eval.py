#!/usr/bin/env python3
"""Agent 08 synthetic held-out evaluation CLI (offline, no benchmarks).

Prints TARGETS and actual synthetic results separately, as JSON by default.
Exit code is non-zero iff the harness observed a promotion of a failed
config (the one hard gate).  This is a synthetic table evaluation only:
it downloads nothing, runs no model, and measures no hardware.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Python"))

from bridge.adaptive_eval import evaluate  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    result = evaluate()
    if "--rows" not in argv:
        result = {k: v for k, v in result.items()
                  if k not in ("rows", "rows_swift_gated_initial")}
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["actual_synthetic"]["promotions_of_failed_configs"] != 0:
        print("FAIL: promotions_of_failed_configs != 0", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
