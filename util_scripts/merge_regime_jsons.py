"""Merge per-regime compute_mi JSON outputs into one file.

Used by `util_scripts/run_mi_eval.sh` after the parallel per-regime fan-out.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = [Path(p) for pattern in args.inputs for p in sorted(glob.glob(pattern))]
    if not paths:
        raise SystemExit(f"No files matched {args.inputs}")

    merged: list[dict] = []
    seen: set[str] = set()
    for p in paths:
        with p.open() as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise SystemExit(f"{p} did not contain a JSON list of regime reports.")
        for row in rows:
            name = row.get("name", "?")
            if name in seen:
                raise SystemExit(f"Duplicate regime '{name}' in {p}.")
            seen.add(name)
            merged.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    print(f"merged {len(merged)} regimes from {len(paths)} files -> {args.output}")


if __name__ == "__main__":
    main()
